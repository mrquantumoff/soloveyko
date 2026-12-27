//! Runs speech models in llama.cpp's server, a program of its own that is downloaded with the first of them.
//!
//! The server only listens on this computer, only answers to a key made up for the run, and never outlives the
//! app: it runs for one song and is ended as soon as the song is done.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};
use std::{fs, thread};

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use serde_json::{Value, json};

use crate::engine::Device;
use crate::models::{self, RemoteFile};
use crate::transcribe::{Dialect, Language};

macro_rules! release {
    () => {
        "b13731"
    };
}

macro_rules! archive {
    ($name:literal, $size:literal, $sha:literal) => {
        RemoteFile {
            name: concat!("llama-", release!(), "-bin-", $name),
            url: concat!("https://github.com/ggml-org/llama.cpp/releases/download/", release!(), "/llama-", release!(), "-bin-", $name),
            size: $size,
            sha256: Some($sha),
        }
    };
}

/// llama.cpp's own builds. None for computers they don't build it for with GPU support.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ARCHIVE: Option<RemoteFile> = Some(archive!("ubuntu-vulkan-x64.tar.gz", 29_531_576, "f0ee3292df6e2fcdf71dafc6469f0f7173689f60d0ded1b3454a0a70fa1510dd"));
#[cfg(all(windows, target_arch = "x86_64"))]
const ARCHIVE: Option<RemoteFile> = Some(archive!("win-vulkan-x64.zip", 31_194_984, "6491e2f8e19dd9f1f6acf2c5944e01a6ff76cb9330ce0b915489d0b8aba68d19"));
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ARCHIVE: Option<RemoteFile> = Some(archive!("macos-arm64.tar.gz", 17_924_252, "35a7e10429a2d908a3e03ec5ed2d8d5a1d2fafd023a000a07eb6f356da04af70"));
#[cfg(not(any(all(target_os = "linux", target_arch = "x86_64"), all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
const ARCHIVE: Option<RemoteFile> = None;

/// The start of the name of every folder of ours. No model's id has a dot in it.
const FOLDER: &str = "llama.cpp-";
const PROGRAM: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

fn folder(name: &str) -> PathBuf {
    models::models_dir().join(format!("{FOLDER}{name}"))
}

fn dir() -> PathBuf {
    folder(release!())
}

fn program() -> PathBuf {
    dir().join(PROGRAM)
}

pub fn installed() -> bool {
    program().is_file()
}

/// What [`install`] still has to download.
pub fn missing_bytes() -> u64 {
    if installed() { 0 } else { ARCHIVE.map_or(0, |a| a.size) }
}

/// The right to change our folders, which only one thread of one process has at a time.
struct Lock {
    _file: File,
    _thread: MutexGuard<'static, ()>,
}

impl Lock {
    /// None while somebody else has it.
    fn take(models: &Path) -> Result<Option<Lock>> {
        static THREAD: Mutex<()> = Mutex::new(());
        let thread = match THREAD.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(None),
        };
        fs::create_dir_all(models)?;
        let file = File::create(models.join("llama.cpp.lock"))?;
        match file.try_lock() {
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            // Not every network drive has locks.
            Ok(()) | Err(fs::TryLockError::Error(_)) => Ok(Some(Lock { _file: file, _thread: thread })),
        }
    }
}

pub fn install(cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    if installed() {
        return Ok(());
    }
    let archive = ARCHIVE.context("llama.cpp, which runs this model, has no version for this kind of computer")?;
    let _lock = loop {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        match Lock::take(&models::models_dir())? {
            Some(lock) => break lock,
            None => thread::sleep(Duration::from_millis(100)),
        }
    };
    // Whoever had the lock may have installed it.
    if installed() {
        return Ok(());
    }
    // Everything happens beside the final place, so a half-unpacked one never looks installed.
    let work = folder("new");
    fs::remove_dir_all(&work).ok();
    let done = put_in_place(&archive, &work, cancel, progress);
    fs::remove_dir_all(&work).ok();
    done?;
    remove_all_but(Some(&dir()));
    Ok(())
}

fn put_in_place(archive: &RemoteFile, work: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    models::fetch(archive, &work.join(archive.name), cancel, progress)?;
    let unpacked = work.join("unpacked");
    fs::create_dir(&unpacked)?;
    // Windows has had this tar since 2018, and it reads zip files too. It garbles letters of other languages in its
    // arguments, so it gets no path that could have any.
    let tar = quiet("tar").arg("-xf").arg(Path::new("..").join(archive.name)).current_dir(&unpacked).stdin(Stdio::null()).output().context("couldn't start tar to unpack llama.cpp")?;
    ensure!(tar.status.success(), "couldn't unpack llama.cpp: {}", String::from_utf8_lossy(&tar.stderr).trim());
    // The tar files keep everything in a folder, the zip files don't.
    let inner = unpacked.join(concat!("llama-", release!()));
    let from = if inner.is_dir() { inner } else { unpacked };
    ensure!(from.join(PROGRAM).is_file(), "llama.cpp's download has no server in it");
    fs::remove_dir_all(dir()).ok();
    let started = Instant::now();
    // Windows can't move a folder while a virus scanner reads the new files in it.
    while let Err(e) = fs::rename(&from, dir()) {
        ensure!(started.elapsed() < Duration::from_secs(5), "couldn't put llama.cpp in place: {e}");
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

/// Removes llama.cpp, unless somebody is installing it right now or it is still `needed`.
pub fn remove_unless(needed: impl FnOnce() -> bool) -> Result<()> {
    if let Some(_lock) = Lock::take(&models::models_dir())?
        && !needed()
    {
        remove_all_but(None);
    }
    Ok(())
}

fn remove_all_but(kept: Option<&Path>) {
    let away = folder("old");
    fs::remove_dir_all(&away).ok();
    for old in fs::read_dir(models::models_dir()).into_iter().flatten().flatten() {
        if old.file_name().to_string_lossy().starts_with(FOLDER) && Some(old.path().as_path()) != kept {
            // One that is running can't be moved on Windows. Deleting it there would leave half of it behind, which
            // still looks installed.
            fs::rename(old.path(), &away).and_then(|()| fs::remove_dir_all(&away)).ok();
        }
    }
}

/// Runs `program` without the console window that Windows would open for it.
fn quiet(program: impl AsRef<OsStr>) -> Command {
    #[cfg_attr(not(windows), expect(unused_mut))]
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// Hides the settings of a llama.cpp the user runs themselves, which would change ours. It also moves an old
/// settings file it finds to a new place.
fn unsettled(command: &mut Command) -> &mut Command {
    for (name, _) in std::env::vars_os().filter(|(n, _)| ["LLAMA_", "MTMD_"].iter().any(|own| n.to_string_lossy().starts_with(own))) {
        command.env_remove(name);
    }
    // Nothing of llama.cpp is in there.
    command.env(if cfg!(windows) { "APPDATA" } else { "XDG_CONFIG_HOME" }, dir().join("settings"))
}

/// Whether llama.cpp finds a GPU it can use. Without one it runs on the CPU and says nothing.
pub fn finds_gpu() -> bool {
    let listed = unsettled(quiet(program()).arg("--list-devices")).stdin(Stdio::null()).output();
    listed.is_ok_and(|o| has_device(&String::from_utf8_lossy(&o.stdout)))
}

/// A line like "  Vulkan0: NVIDIA GeForce RTX 5080 (16303 MiB, 10371 MiB free)" for each device, or "  (none)".
fn has_device(listed: &str) -> bool {
    listed.lines().any(|l| l.starts_with("  ") && l.contains(": "))
}

/// A running server with one model loaded.
pub struct Server {
    process: Arc<Process>,
    url: String,
    key: String,
    agent: ureq::Agent,
}

/// The server's process, which ends with this value, and with the app even if that crashes.
struct Process {
    child: Mutex<Child>,
    /// The last lines it wrote, to explain why it stopped.
    log: Arc<Mutex<Vec<String>>>,
    #[cfg(windows)]
    _job: job::Job,
}

/// Ends the server when our end of its standard input closes, which the system sees to if we crash.
#[cfg(unix)]
const GUARD: &str = r#"exec 3<&0; "$0" "$@" </dev/null & server=$!; (cat <&3 >/dev/null; kill -9 $server) 2>/dev/null & exec 3<&-; wait $server"#;

impl Process {
    fn start(args: &[String], key: &str) -> Result<Process> {
        #[cfg(unix)]
        let mut command = {
            let mut c = quiet("/bin/sh");
            c.arg("-c").arg(GUARD).arg(program());
            c
        };
        #[cfg(windows)]
        let mut command = quiet(program());
        let mut child = unsettled(&mut command).args(args).env("LLAMA_API_KEY", key).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().context("couldn't start llama.cpp")?;
        #[cfg(windows)]
        let job = job::Job::holding(&child).inspect_err(|_| {
            child.kill().ok();
        })?;
        let log = Arc::new(Mutex::new(Vec::new()));
        let (lines, written) = (BufReader::new(child.stderr.take().unwrap()), log.clone());
        thread::spawn(move || {
            for line in lines.lines().map_while(Result::ok) {
                let mut log = written.lock().unwrap();
                if log.len() >= 40 {
                    log.remove(0);
                }
                log.push(line);
            }
        });
        Ok(Process {
            child: Mutex::new(child),
            log,
            #[cfg(windows)]
            _job: job,
        })
    }

    fn stop(&self) {
        let mut child = self.child.lock().unwrap();
        // The guard ends the server and then itself. On Windows there is none, and this is the server.
        drop(child.stdin.take());
        #[cfg(windows)]
        child.kill().ok();
        child.wait().ok();
    }

    /// Why it stopped, if it did.
    fn stopped(&self) -> Option<String> {
        let status = self.child.lock().unwrap().try_wait().ok()??;
        // The Windows code for a missing library.
        if status.code() == Some(0xC000_0135_u32 as i32) {
            return Some("llama.cpp needs the Microsoft Visual C++ Redistributable. Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe".into());
        }
        // The last lines may still be on their way.
        thread::sleep(Duration::from_millis(100));
        let log = self.log.lock().unwrap();
        let telling = log.iter().rev().find(|l| ["error", "failed", "cannot"].iter().any(|w| l.to_lowercase().contains(w))).or(log.last());
        Some(format!("llama.cpp stopped ({status}): {}", telling.map_or("it gave no reason", |l| l.trim())))
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.stop();
    }
}

fn key() -> String {
    use std::hash::{BuildHasher, Hasher, RandomState};
    (0..4).map(|_| format!("{:016x}", RandomState::new().build_hasher().finish())).collect()
}

impl Server {
    /// Starts the server and waits until `model` is loaded.
    pub fn start(model: &Path, audio: &Path, device: Device, cancel: &AtomicBool) -> Result<Server> {
        // Asking the system for a free port leaves a moment in which another program could take it. The server
        // then stops with an error, and nothing is sent to the other one, since we wait for ours to answer.
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let text = |p: &Path| p.to_string_lossy().into_owned();
        let mut args = vec!["-m".into(), text(model), "--mmproj".into(), text(audio)];
        let port_text = port.to_string();
        args.extend(["--host", "127.0.0.1", "--port", &port_text, "--offline", "--no-ui", "-np", "1", "-c", "4096", "--reasoning", "off"].map(String::from));
        // Settings for the whole computer can't be hidden from it, so the ones that would stop it are set again.
        args.extend(["--api-prefix", "", "--ssl-key-file", "", "--chat-template", ""].map(String::from));
        args.extend(match device {
            Device::Gpu => ["-ngl", "auto", "--mmproj-offload"].map(String::from).to_vec(),
            Device::Cpu => ["-ngl", "0", "--no-mmproj-offload", "-dev", "none"].map(String::from).to_vec(),
        });
        let key = key();
        let process = Arc::new(Process::start(&args, &key)?);
        let agent = ureq::Agent::config_builder().http_status_as_error(false).proxy(None).build().into();
        let server = Server { process, url: format!("http://127.0.0.1:{port}"), key, agent };
        let started = Instant::now();
        loop {
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            if let Some(why) = server.process.stopped() {
                bail!(why);
            }
            if server.agent.get(format!("{}/health", server.url)).call().is_ok_and(|r| r.status() == 200) {
                return Ok(server);
            }
            ensure!(started.elapsed() < Duration::from_secs(300), "llama.cpp took more than 5 minutes to load the model");
            thread::sleep(Duration::from_millis(100));
        }
    }

    /// The words sung in `wav`, 16 kHz mono of at most 30 s.
    pub fn transcribe(&self, wav: &[f32], dialect: Dialect, language: Option<Language>, cancel: &AtomicBool) -> Result<String> {
        // Room for the fastest rap in a script that takes several tokens a word. A model that repeats itself
        // without end stops here.
        let most = 32 + wav.len() / 16_000 * 16;
        let (path, kind, body) = match dialect {
            Dialect::Qwen3Asr => chat(wav, language, most),
            Dialect::CohereTranscribe | Dialect::Other => form(wav, language, most),
        };
        let done = AtomicBool::new(false);
        thread::scope(|s| {
            // Answers can take a while on a CPU, and only ending the server cuts one short.
            s.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        self.process.stop();
                        break;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            });
            let reply = self.ask(path, kind, &body);
            done.store(true, Ordering::Relaxed);
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            let reply = reply.map_err(|e| self.process.stopped().map_or(e, anyhow::Error::msg))?;
            let text = reply["text"].as_str().or_else(|| reply["choices"][0]["message"]["content"].as_str());
            // Qwen's models name the language first.
            let text = text.context("llama.cpp answered without a transcript")?;
            Ok(text.rsplit("<asr_text>").next().unwrap_or_default().trim().to_string())
        })
    }

    fn ask(&self, path: &str, kind: &str, body: &[u8]) -> Result<Value> {
        let mut reply = self.agent.post(format!("{}{path}", self.url)).header("Authorization", format!("Bearer {}", self.key)).content_type(kind).send(body)?;
        let text = reply.body_mut().read_to_string()?;
        let value: Value = serde_json::from_str(&text).with_context(|| format!("llama.cpp answered: {}", text.chars().take(200).collect::<String>()))?;
        if let Some(message) = value["error"]["message"].as_str() {
            bail!("llama.cpp couldn't transcribe this: {message}");
        }
        Ok(value)
    }
}

/// Qwen3-ASR takes the language as the start of its own answer. The server's transcription page only passes on
/// languages the model lists, and it writes some others well enough to be useful.
fn chat(wav: &[f32], language: Option<Language>, most: usize) -> (&'static str, &'static str, Vec<u8>) {
    let audio = base64::engine::general_purpose::STANDARD.encode(pcm(wav));
    let mut messages = vec![json!({ "role": "user", "content": [{ "type": "input_audio", "input_audio": { "data": audio, "format": "wav" } }] })];
    if let Some(language) = language {
        messages.push(json!({ "role": "assistant", "content": format!("language {}<asr_text>", language.name) }));
    }
    let body = json!({ "messages": messages, "temperature": 0, "max_tokens": most, "cache_prompt": false });
    ("/v1/chat/completions", "application/json", body.to_string().into_bytes())
}

fn form(wav: &[f32], language: Option<Language>, most: usize) -> (&'static str, &'static str, Vec<u8>) {
    const EDGE: &str = "soloveyko-5f0d6a1c9b7e4d32";
    let most = most.to_string();
    let mut body = Vec::new();
    for (name, value) in [("response_format", "json"), ("temperature", "0"), ("max_tokens", &most), ("language", language.map_or("", |l| l.code))] {
        if !value.is_empty() {
            body.extend(format!("--{EDGE}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes());
        }
    }
    body.extend(format!("--{EDGE}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\n").bytes());
    body.extend(pcm(wav));
    body.extend(format!("\r\n--{EDGE}--\r\n").bytes());
    ("/v1/audio/transcriptions", "multipart/form-data; boundary=soloveyko-5f0d6a1c9b7e4d32", body)
}

/// A WAV file of 16-bit, 16 kHz mono sound.
fn pcm(wav: &[f32]) -> Vec<u8> {
    let bytes = wav.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    for half in [1u16, 1] {
        out.extend(half.to_le_bytes());
    }
    out.extend(16_000u32.to_le_bytes());
    out.extend(32_000u32.to_le_bytes());
    for half in [2u16, 16] {
        out.extend(half.to_le_bytes());
    }
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    out.extend(wav.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    out
}

#[cfg(windows)]
mod job {
    //! A job object closes with the process that made it, and takes the processes in it along.

    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use anyhow::{Context, Result};
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    pub struct Job(HANDLE);

    // The handle is only ever closed, which any thread may do.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        pub fn holding(child: &Child) -> Result<Job> {
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            unsafe {
                let job = Job(CreateJobObjectW(None, None).context("couldn't make a job for llama.cpp")?);
                SetInformationJobObject(job.0, JobObjectExtendedLimitInformation, (&raw const info).cast(), size_of_val(&info) as u32)?;
                AssignProcessToJobObject(job.0, HANDLE(child.as_raw_handle()))?;
                Ok(job)
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) }.ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_wav_file() {
        let file = pcm(&[0.0, 1.0, -2.0]);
        assert_eq!(file.len(), 50);
        assert_eq!(&file[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(file[4..8].try_into().unwrap()), 42);
        assert_eq!(&file[44..], [0, 0, 255, 127, 1, 128]);
    }

    #[test]
    fn a_computer_without_a_gpu_is_noticed() {
        assert!(has_device("Available devices:\r\n  Vulkan0: NVIDIA GeForce RTX 5080 (16303 MiB, 10371 MiB free)\r\n"));
        assert!(!has_device("Available devices:\n  (none)\n"));
        assert!(!has_device(""));
    }

    #[test]
    fn only_one_at_a_time_changes_the_folders() {
        let dir = std::env::temp_dir().join(format!("soloveyko-lock-{}", std::process::id()));
        let first = Lock::take(&dir).unwrap();
        assert!(first.is_some());
        thread::scope(|s| s.spawn(|| assert!(Lock::take(&dir).unwrap().is_none())).join().unwrap());
        drop(first);
        // A process another test starts at this moment holds the file open for an instant.
        assert!((0..200).any(|_| {
            thread::sleep(Duration::from_millis(10));
            Lock::take(&dir).unwrap().is_some()
        }));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn the_guard_ends_the_server_with_us_and_passes_its_failure_on() {
        let run = |program: &str, args: &[&str]| Command::new("/bin/sh").arg("-c").arg(GUARD).arg(program).args(args).stdin(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap();
        let mut failing = run("sh", &["-c", "exit 7"]);
        // Waiting would close its input, which is what ends the server.
        let status = loop {
            match failing.try_wait().unwrap() {
                Some(status) => break status,
                None => thread::sleep(Duration::from_millis(10)),
            }
        };
        assert_eq!(status.code(), Some(7));
        let mut running = run("sleep", &["60"]);
        thread::sleep(Duration::from_millis(200));
        assert!(running.try_wait().unwrap().is_none());
        let started = Instant::now();
        drop(running.stdin.take());
        assert!(!running.wait().unwrap().success());
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}

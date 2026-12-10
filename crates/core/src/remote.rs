//! Songs from links. A Spotify track link gives the song's title, artists and length, and the audio comes from
//! the YouTube upload that matches it. Any other link goes straight to yt-dlp. Downloads keep yt-dlp's own
//! container (m4a or mp3, which `audio::decode` reads), so ffmpeg is not needed.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Link {
    /// A Spotify track id.
    Spotify(String),
    /// Any http(s) URL, handed to yt-dlp.
    Url(String),
}

/// Reads a pasted link: a Spotify track URL or URI, or any http(s) URL.
pub fn parse_link(input: &str) -> Result<Link> {
    let input = input.trim();
    if let Some(id) = input.strip_prefix("spotify:track:") {
        return spotify_id(id).map(Link::Spotify);
    }
    let Some(rest) = input.strip_prefix("https://").or_else(|| input.strip_prefix("http://")) else {
        bail!("Paste a Spotify track link or a link yt-dlp can download, starting with https://");
    };
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    if host == "open.spotify.com" || host == "spotify.link" {
        let mut parts = path.split(['?', '#']).next().unwrap_or("").split('/').filter(|p| !p.is_empty() && !p.starts_with("intl-"));
        return match (parts.next(), parts.next()) {
            (Some("track"), Some(id)) => spotify_id(id).map(Link::Spotify),
            _ => bail!("Only Spotify track links work, not albums, playlists or short links"),
        };
    }
    Ok(Link::Url(input.to_string()))
}

fn spotify_id(id: &str) -> Result<String> {
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
        bail!("That Spotify link has no track id");
    }
    Ok(id.to_string())
}

/// What a link points to.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Track {
    pub title: String,
    pub artists: Vec<String>,
    /// Seconds, when the source knows it.
    pub duration: Option<f64>,
    /// "Artist - Title", safe to use as a file name.
    pub name: String,
}

impl Track {
    fn new(title: String, artists: Vec<String>, duration: Option<f64>) -> Track {
        let label = if artists.is_empty() { title.clone() } else { format!("{} - {}", artists.join(", "), title) };
        Track { title, artists, duration, name: file_name(&label) }
    }
}

/// A YouTube upload: a search result, or the one picked for a Spotify track.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Video {
    pub url: String,
    pub title: String,
    pub channel: String,
    pub duration: f64,
    pub thumbnail: Option<String>,
}

/// Looks up the title, artists and length a link points to.
pub fn resolve(link: &Link, cancel: &AtomicBool) -> Result<Track> {
    match link {
        Link::Spotify(id) => spotify_track(id),
        Link::Url(url) => {
            let out = ytdlp(&["-J", "--no-playlist", "--skip-download", "--flat-playlist", "--", url], cancel, &mut |_| {})?;
            let info: Value = serde_json::from_str(out.trim()).context("yt-dlp printed something other than JSON")?;
            if info["_type"].as_str().is_some_and(|t| t != "video") {
                bail!("That link is a playlist or channel. Paste a link to one song.");
            }
            let text = |k: &str| info[k].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
            let duration = info["duration"].as_f64();
            if let (Some(track), Some(artist)) = (text("track"), text("artist").or_else(|| text("creator"))) {
                return Ok(Track::new(track, artist.split(", ").map(String::from).collect(), duration));
            }
            let title = strip_tags(&text("title").context("yt-dlp found no title for that link")?);
            Ok(match title.split_once(" - ") {
                Some((artist, title)) => Track::new(title.trim().to_string(), vec![artist.trim().to_string()], duration),
                None => {
                    let uploader = text("uploader").or_else(|| text("channel"));
                    Track::new(title, uploader.map(|u| vec![u.trim_end_matches(" - Topic").to_string()]).unwrap_or_default(), duration)
                }
            })
        }
    }
}

/// Bracketed words in video titles that describe the upload rather than the song.
const UPLOAD_TAGS: &[&str] = &["official", "video", "audio", "lyrics", "lyric", "visualizer", "visualiser", "hd", "hq", "4k", "remaster", "remastered", "mv", "explicit", "clean"];

/// Drops "(Official Video)", "[4K Remaster]" and the like from a video title.
fn strip_tags(title: &str) -> String {
    let mut out = String::new();
    let mut rest = title;
    while let Some(open) = rest.find(['(', '[']) {
        let close = if rest[open..].starts_with('(') { ')' } else { ']' };
        let Some(len) = rest[open..].find(close) else { break };
        let inner = rest[open + 1..open + len].to_lowercase();
        out.push_str(&rest[..open]);
        if !UPLOAD_TAGS.iter().any(|t| has_word(&inner, t)) {
            out.push_str(&rest[open..=open + len]);
        }
        rest = &rest[open + len + 1..];
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

const EMBED_DATA: &str = r#"<script id="__NEXT_DATA__" type="application/json">"#;

/// Reads the track from Spotify's public embed page, which needs no account or API key.
fn spotify_track(id: &str) -> Result<Track> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent("Mozilla/5.0 (compatible; soloveyko)")
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .into();
    let html = agent
        .get(&format!("https://open.spotify.com/embed/track/{id}"))
        .call()
        .context("Couldn't reach Spotify")?
        .body_mut()
        .read_to_string()
        .context("Couldn't read Spotify's reply")?;
    parse_spotify_embed(&html)
}

fn parse_spotify_embed(html: &str) -> Result<Track> {
    let unreadable = || anyhow!("Spotify's page has changed, so the track couldn't be read. Paste a YouTube link instead.");
    let start = html.find(EMBED_DATA).ok_or_else(unreadable)? + EMBED_DATA.len();
    let end = start + html[start..].find("</script>").ok_or_else(unreadable)?;
    let data: Value = serde_json::from_str(&html[start..end]).map_err(|_| unreadable())?;
    let entity = &data["props"]["pageProps"]["state"]["data"]["entity"];
    let title = entity["title"].as_str().or(entity["name"].as_str()).ok_or_else(|| anyhow!("Spotify has no track with that link"))?;
    let artists = entity["artists"].as_array().into_iter().flatten().filter_map(|a| a["name"].as_str().map(String::from)).collect();
    Ok(Track::new(title.to_string(), artists, entity["duration"].as_f64().map(|ms| ms / 1000.0)))
}

/// How far a YouTube upload's length may stray from Spotify's. Other edits (music video intros, radio cuts)
/// differ by more, and their timings wouldn't fit the released song.
const MAX_DURATION_DELTA: f64 = 3.0;
const SEARCH_RESULTS: u32 = 10;
/// Words that mark a different recording unless the Spotify title has them too.
const OTHER_VERSIONS: &[&str] = &["live", "cover", "remix", "instrumental", "karaoke", "sped up", "slowed", "nightcore", "reverb", "8d", "acoustic", "concert"];

/// Finds the YouTube upload of `track`: the same length within a few seconds, not a live or other version,
/// preferring YouTube's auto-generated "Topic" uploads of the album audio, then the artist's own channel.
pub fn find_match(track: &Track, cancel: &AtomicBool) -> Result<Video> {
    let duration = track.duration.context("The track's length is unknown, so its upload can't be checked")?;
    let candidates = search(&format!("{} - {}", track.artists.join(" "), track.title), cancel)?;
    pick_match(track, duration, candidates.into_iter()).ok_or_else(|| {
        anyhow!("No YouTube upload of {} is {} long. Paste a YouTube link to the right version instead.", track.name, clock(duration))
    })
}

/// Searches YouTube, skipping live streams and other results without a length.
pub fn search(query: &str, cancel: &AtomicBool) -> Result<Vec<Video>> {
    let query = format!("ytsearch{SEARCH_RESULTS}:{}", query.trim());
    let out = ytdlp(&["-J", "--flat-playlist", "--", &query], cancel, &mut |_| {})?;
    let results: Value = serde_json::from_str(out.trim()).context("yt-dlp printed something other than JSON")?;
    Ok(results["entries"].as_array().into_iter().flatten().filter_map(video).collect())
}

fn video(e: &Value) -> Option<Video> {
    let thumbnails = e["thumbnails"].as_array().into_iter().flatten();
    let thumbnail = thumbnails.filter_map(|t| Some((t["width"].as_u64().unwrap_or(0), t["url"].as_str()?))).min_by_key(|(w, _)| if *w >= 240 { *w } else { u64::MAX - 1 - w });
    Some(Video {
        url: e["url"].as_str().or(e["webpage_url"].as_str())?.to_string(),
        title: e["title"].as_str()?.to_string(),
        channel: e["channel"].as_str().or(e["uploader"].as_str()).unwrap_or("").to_string(),
        duration: e["duration"].as_f64()?,
        thumbnail: thumbnail.map(|(_, url)| url.to_string()),
    })
}

fn pick_match(track: &Track, duration: f64, candidates: impl Iterator<Item = Video>) -> Option<Video> {
    let wanted = track.title.to_lowercase();
    let artists: Vec<String> = track.artists.iter().map(|a| a.to_lowercase()).collect();
    candidates
        .filter(|c| (c.duration - duration).abs() <= MAX_DURATION_DELTA)
        .filter(|c| {
            let title = c.title.to_lowercase();
            !OTHER_VERSIONS.iter().any(|w| has_word(&title, w) && !has_word(&wanted, w))
        })
        .min_by(|a, b| rank(a, &artists).cmp(&rank(b, &artists)).then((a.duration - duration).abs().total_cmp(&(b.duration - duration).abs())))
}

fn rank(c: &Video, artists: &[String]) -> u8 {
    let channel = c.channel.to_lowercase();
    if channel.ends_with(" - topic") {
        0
    } else if artists.iter().any(|a| channel.contains(a.as_str())) {
        1
    } else {
        2
    }
}

fn has_word(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(i, _)| {
        let before = text[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
        let after = text[i + word.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
        before && after
    })
}

fn clock(seconds: f64) -> String {
    let s = seconds.round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

const PROGRESS: &str = "soloveyko-progress:";
const FILE: &str = "soloveyko-file:";

/// Downloads the audio of `url` into `dir` as `<name>.<ext>` and returns its path. `progress` gets 0..1.
pub fn download(url: &str, dir: &Path, name: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let template = dir.join(format!("{}.%(ext)s", name.replace('%', "%%")));
    let template = template.to_str().context("The download folder's path isn't valid UTF-8")?;
    let progress_template = format!("download:{PROGRESS}%(progress.downloaded_bytes)s/%(progress.total_bytes,progress.total_bytes_estimate)s");
    let print = format!("after_move:{FILE}%(filepath)s");
    let args = [
        "--no-playlist",
        "-f",
        "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio[ext=mp3]/best[ext=mp4]",
        "--no-part",
        "--progress",
        "--newline",
        "--progress-template",
        &progress_template,
        "--print",
        &print,
        "-o",
        template,
        "--",
        url,
    ];
    let mut file = None;
    ytdlp(&args, cancel, &mut |line| {
        if let Some(p) = line.strip_prefix(PROGRESS) {
            let mut nums = p.split('/').map(|n| n.trim().parse::<f64>().ok());
            if let (Some(Some(done)), Some(Some(total))) = (nums.next(), nums.next()) {
                progress((done / total.max(1.0)).clamp(0.0, 1.0) as f32);
            }
        } else if let Some(f) = line.strip_prefix(FILE) {
            file = Some(PathBuf::from(f.trim()));
        }
    })?;
    file.filter(|f| f.is_file()).context("yt-dlp finished without saving any audio")
}

/// Runs yt-dlp, passing each output line to `on_line`, and returns its standard output. Cancelling kills it.
fn ytdlp(args: &[&str], cancel: &AtomicBool, on_line: &mut dyn FnMut(&str)) -> Result<String> {
    let mut child = Command::new(ytdlp_path())
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => anyhow!("yt-dlp isn't installed. Install it from https://github.com/yt-dlp/yt-dlp and try again."),
            _ => anyhow!("Couldn't start yt-dlp: {e}"),
        })?;
    let (tx, rx) = mpsc::channel::<(bool, String)>();
    let forward = |stream: Box<dyn Read + Send>, is_err: bool, tx: mpsc::Sender<(bool, String)>| {
        std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if tx.send((is_err, line)).is_err() {
                    break;
                }
            }
        })
    };
    forward(Box::new(child.stdout.take().unwrap()), false, tx.clone());
    forward(Box::new(child.stderr.take().unwrap()), true, tx);
    let mut stdout = String::new();
    let mut errors = Vec::new();
    loop {
        if cancel.load(Ordering::Relaxed) {
            child.kill().ok();
            child.wait().ok();
            bail!("Download cancelled");
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok((is_err, line)) => {
                on_line(&line);
                if is_err {
                    if line.starts_with("ERROR") {
                        errors.push(line);
                    }
                } else if !line.starts_with(PROGRESS) {
                    stdout.push_str(&line);
                    stdout.push('\n');
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait()?;
    if !status.success() {
        let detail = errors.last().map(|e| e.trim_start_matches("ERROR:").trim().to_string()).unwrap_or_else(|| format!("exit status {status}"));
        bail!("yt-dlp failed: {detail}");
    }
    Ok(stdout)
}

/// yt-dlp from `SOLOVEYKO_YTDLP`, the PATH, or the usual install folders that apps started from a desktop
/// menu don't have on their PATH (Homebrew, pip --user).
fn ytdlp_path() -> PathBuf {
    if let Some(p) = std::env::var_os("SOLOVEYKO_YTDLP") {
        return p.into();
    }
    let on_path = std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|d| d.join("yt-dlp").is_file() || d.join("yt-dlp.exe").is_file())
    });
    if !on_path {
        let home = dirs::home_dir().unwrap_or_default();
        let known = [PathBuf::from("/opt/homebrew/bin/yt-dlp"), PathBuf::from("/usr/local/bin/yt-dlp"), home.join(".local/bin/yt-dlp")];
        if let Some(found) = known.into_iter().find(|p| p.is_file()) {
            return found;
        }
    }
    PathBuf::from("yt-dlp")
}

/// Makes `name` safe as a file name on every OS.
fn file_name(name: &str) -> String {
    let cleaned: String = name.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { ' ' } else { c }).collect();
    let joined = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed: String = joined.trim_matches('.').chars().take(120).collect();
    if trimmed.is_empty() { "Song".to_string() } else { trimmed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_links() {
        assert_eq!(parse_link("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc").unwrap(), Link::Spotify("4cOdK2wGLETKBW3PvgPWqT".into()));
        assert_eq!(parse_link(" https://open.spotify.com/intl-de/track/4cOd ").unwrap(), Link::Spotify("4cOd".into()));
        assert_eq!(parse_link("spotify:track:4cOd").unwrap(), Link::Spotify("4cOd".into()));
        assert_eq!(parse_link("https://youtu.be/dQw4w9WgXcQ").unwrap(), Link::Url("https://youtu.be/dQw4w9WgXcQ".into()));
        assert!(parse_link("https://open.spotify.com/album/abc").is_err());
        assert!(parse_link("--exec rm").is_err());
        assert!(parse_link("file:///etc/passwd").is_err());
    }

    #[test]
    fn reads_the_spotify_embed() {
        let html = format!(
            r#"<html>{EMBED_DATA}{{"props":{{"pageProps":{{"state":{{"data":{{"entity":{{"title":"Never Gonna Give You Up","artists":[{{"name":"Rick Astley"}}],"duration":213560}}}}}}}}}}}}</script></html>"#
        );
        let t = parse_spotify_embed(&html).unwrap();
        assert_eq!((t.title.as_str(), t.artists.as_slice(), t.duration), ("Never Gonna Give You Up", ["Rick Astley".to_string()].as_slice(), Some(213.56)));
        assert_eq!(t.name, "Rick Astley - Never Gonna Give You Up");
    }

    fn candidate(title: &str, channel: &str, duration: f64) -> Video {
        Video { url: format!("https://youtu.be/{title}"), title: title.into(), channel: channel.into(), duration, thumbnail: None }
    }

    #[test]
    fn picks_the_album_upload() {
        let track = Track::new("Song".into(), vec!["Artist".into()], Some(200.0));
        let pick = |cands: Vec<Video>| pick_match(&track, 200.0, cands.into_iter()).map(|m| m.title);
        assert_eq!(
            pick(vec![candidate("Song (Official Video)", "Artist", 230.0), candidate("Song", "Fan", 200.5), candidate("Song", "Artist - Topic", 201.0)]),
            Some("Song".into())
        );
        assert_eq!(pick(vec![candidate("Song (Live)", "Artist", 200.0), candidate("Song", "Artist", 202.0)]).as_deref(), Some("Song"));
        assert_eq!(pick(vec![candidate("Song (Official Video)", "Artist", 260.0)]), None);
        assert_eq!(pick(vec![candidate("Song (Deliver Us)", "Artist", 200.0)]).as_deref(), Some("Song (Deliver Us)"));
    }

    #[test]
    fn strips_upload_tags() {
        assert_eq!(strip_tags("Rick Astley - Never Gonna Give You Up (Official Video) (4K Remaster)"), "Rick Astley - Never Gonna Give You Up");
        assert_eq!(strip_tags("Song (feat. Someone) [Official Lyric Video]"), "Song (feat. Someone)");
    }

    #[test]
    fn reads_search_results() {
        let entry: Value = serde_json::from_str(
            r#"{"url":"https://www.youtube.com/watch?v=a","title":"Song","channel":"Artist","duration":200,
                "thumbnails":[{"url":"small","width":168},{"url":"medium","width":360},{"url":"large","width":720}]}"#,
        )
        .unwrap();
        let v = video(&entry).unwrap();
        assert_eq!((v.channel.as_str(), v.duration, v.thumbnail.as_deref()), ("Artist", 200.0, Some("medium")));
        assert!(video(&serde_json::json!({"url": "u", "title": "Live now"})).is_none());
    }

    #[test]
    fn names_files_safely() {
        assert_eq!(file_name("AC/DC - What? <Live>"), "AC DC - What Live");
        assert_eq!(file_name("..."), "Song");
    }
}

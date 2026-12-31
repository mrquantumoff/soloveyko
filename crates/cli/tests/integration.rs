use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_soloveyko-cli")
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("soloveyko-cli-{label}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_model_added_before_it_was_built_in_is_listed_once() {
    let dir = temp_dir("built-in");
    fs::create_dir_all(dir.join("solovey")).unwrap();
    fs::write(dir.join("solovey/model.json"), "{}").unwrap();
    let list = Command::new(bin()).args(["models", "list", "--json"]).env("SOLOVEYKO_MODELS", &dir).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&list.stderr), "");
    let models: Vec<Value> = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(models.iter().filter(|m| m["id"] == "solovey").count(), 1);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_system_models_and_match() {
    let sys = Command::new(bin()).args(["system", "--json"]).output().unwrap();
    assert!(sys.status.success(), "stderr: {}", String::from_utf8_lossy(&sys.stderr));
    let sys_json: Value = serde_json::from_slice(&sys.stdout).unwrap();
    assert!(sys_json.get("os").is_some());
    assert!(sys_json.get("modelsDir").is_some());
    assert_eq!(sys_json["recommendedTranscriber"], "cohere-transcribe");
    assert!(sys_json.get("fits").unwrap().as_array().unwrap().len() >= 5);

    let models = Command::new(bin()).args(["models", "list", "--json"]).output().unwrap();
    assert!(models.status.success());
    let models_json: Value = serde_json::from_slice(&models.stdout).unwrap();
    let arr = models_json.as_array().unwrap();
    assert!(arr.iter().any(|m| m["id"] == "omni-1b"));
    assert!(arr.iter().any(|m| m["id"] == "mdx-voc-ft"));

    let mcp_status = Command::new(bin()).args(["mcp", "status", "--json"]).output().unwrap();
    assert!(mcp_status.status.success(), "stderr: {}", String::from_utf8_lossy(&mcp_status.stderr));
    let mcp_json: Value = serde_json::from_slice(&mcp_status.stdout).unwrap();
    assert_eq!(mcp_json["args"], json!(["mcp"]));
    let client_ids: Vec<&str> = mcp_json["clients"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    assert_eq!(client_ids, ["claude-code", "claude-desktop", "codex"]);

    let dir = temp_dir("match");
    fs::write(dir.join("01 - Playboi Carti - Sky [Official Video].mp3"), b"").unwrap();
    fs::write(dir.join("playboi carti - sky.txt"), b"wake up").unwrap();
    fs::write(dir.join("orphan.lrc"), b"[00:01.00]orphan").unwrap();

    let m = Command::new(bin()).arg("match").arg(&dir).arg("--json").output().unwrap();
    assert!(m.status.success());
    let m_json: Value = serde_json::from_slice(&m.stdout).unwrap();
    assert_eq!(m_json["pairs"].as_array().unwrap().len(), 1);
    assert!(!m_json["pairs"][0]["guessed"].as_bool().unwrap());
    assert_eq!(m_json["unpairedLyrics"].as_array().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_inspect_edit_convert_and_dry_run_batch() {
    let dir = temp_dir("edit");
    let lrc = dir.join("song.lrc");
    let ttml = dir.join("song.ttml");
    let audio = dir.join("song.wav");
    fs::write(&audio, b"").unwrap();
    fs::write(&lrc, "[00:01.00]<00:01.00>Hello <00:01.50>world <00:02.00>\n").unwrap();

    // convert LRC -> TTML
    let conv = Command::new(bin())
        .args(["convert", lrc.to_str().unwrap(), "--to", "ttml", "--lang", "en", "-o", ttml.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(conv.status.success(), "stderr: {}", String::from_utf8_lossy(&conv.stderr));
    let xml = fs::read_to_string(&ttml).unwrap();
    assert!(xml.contains(r#"itunes:timing="Word""#));
    assert!(xml.contains("Hello"));

    // inspect TTML
    let insp = Command::new(bin())
        .args(["inspect", ttml.to_str().unwrap(), "--words", "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_json: Value = serde_json::from_slice(&insp.stdout).unwrap();
    assert_eq!(insp_json["timing"], "Word");
    assert_eq!(insp_json["timedWords"], 2);
    assert!(insp_json["doc"]["sections"].is_array());

    // edit metadata + negative offset + patch
    let patch_path = dir.join("patch.json");
    fs::write(
        &patch_path,
        r#"[{"op":"edit_line","lineId":"L1","text":"Hi there"}]"#,
    )
    .unwrap();
    let edit = Command::new(bin())
        .args([
            "edit",
            ttml.to_str().unwrap(),
            "--title",
            "My Song",
            "--artist",
            "Tester",
            "--offset",
            "-0.25",
            "--patch",
            patch_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(edit.status.success(), "stderr: {}", String::from_utf8_lossy(&edit.stderr));
    let edit_json: Value = serde_json::from_slice(&edit.stdout).unwrap();
    assert_eq!(edit_json["applied"], 3);
    assert_eq!(edit_json["inspection"]["info"]["title"], "My Song");
    let updated_xml = fs::read_to_string(&ttml).unwrap();
    assert!(updated_xml.contains("0.750"));
    assert!(updated_xml.contains("Hi"));

    // dry-run batch with --jsonl (succeeds even when models aren't downloaded in CI)
    let batch = Command::new(bin())
        .args([
            "batch",
            dir.to_str().unwrap(),
            "--dry-run",
            "--aligner",
            "omni-300m",
            "--separator",
            "none",
            "--jsonl",
        ])
        .output()
        .unwrap();
    assert!(batch.status.success(), "stderr: {}", String::from_utf8_lossy(&batch.stderr));
    let events: Vec<Value> = String::from_utf8_lossy(&batch.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(events.iter().any(|e| e["event"] == "started"));
    assert!(events.iter().any(|e| e["event"] == "finished" && e["report"]["dryRun"] == 1));

    // dry-run batch with manifest distinguishing `"separatorId": null`
    let manifest_path = dir.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string(&json!({
            "separatorId": null,
            "dryRun": true,
            "pairs": [{ "audio": audio, "lyrics": lrc }]
        }))
        .unwrap(),
    )
    .unwrap();
    let batch_manifest = Command::new(bin())
        .args(["batch", "--manifest", manifest_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(batch_manifest.status.success(), "stderr: {}", String::from_utf8_lossy(&batch_manifest.stderr));
    let bm_json: Value = serde_json::from_slice(&batch_manifest.stdout).unwrap();
    assert_eq!(bm_json["dryRun"], 1);

    // open fails cleanly on standalone headless CLI
    let open = Command::new(bin()).args(["open"]).output().unwrap();
    assert!(!open.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_edit_keeps_what_it_was_not_asked_to_change() {
    let dir = temp_dir("patch");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let run = |args: &[&str]| {
        let out = Command::new(bin()).arg("edit").args(args).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    fs::write(dir.join("song"), "[Verse 1: Ada]\r\none\r\n\r\n[Solo]\r\ntwo").unwrap();
    assert_eq!(run(&[&path("song"), "--set-line", "L2=too"]), (true, String::new()));
    assert_eq!(fs::read_to_string(dir.join("song")).unwrap(), "[Verse 1: Ada]\r\none\r\n\r\n[Solo]\r\ntoo");

    // A word that gets the last missing time makes a word-timed file.
    fs::write(dir.join("song.ttml"), r#"<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p><span begin="1" end="2">one</span> <span>two</span></p></div></body></tt>"#).unwrap();
    fs::write(dir.join("patch.json"), r#"[{"op":"set_word_time","lineId":"L1","lane":"main","index":1,"begin":2,"end":3}]"#).unwrap();
    assert!(run(&[&path("song.ttml"), "--patch", &path("patch.json"), "-o", &path("song.lrc")]).0);
    assert_eq!(fs::read_to_string(dir.join("song.lrc")).unwrap(), "[00:01.00]<00:01.00>one <00:02.00>two <00:03.00>");

    fs::write(dir.join("part.json"), r#"[{"op":"set_song_part","section":0,"songPart":"Chorus"}]"#).unwrap();
    let (done, notice) = run(&[&path("song"), "--patch", &path("part.json")]);
    assert!(done && notice.contains("written anew"), "{notice}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcp_stdio_lifecycle_tools_resources_prompts_and_errors() {
    let dir = temp_dir("mcp");
    let lyrics_path = dir.join("song.txt");
    let ttml_path = dir.join("song.ttml");
    let audio_path = dir.join("song.wav");
    fs::write(&audio_path, b"").unwrap();
    fs::write(&lyrics_path, "[Verse]\nhello world\n").unwrap();

    let mut child = Command::new(bin())
        .arg("mcp")
        .env("SOLOVEYKO_MODELS", dir.join("models"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    fn rpc(stdin: &mut impl Write, reader: &mut impl BufRead, req: Value) -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON-RPC stdout line {line:?}: {e}"))
    }

    // 1. initialize
    let init = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "test-client", "version": "1.0" }
        }
    }));
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["serverInfo"]["name"], "soloveyko");

    // 2. notifications/initialized produces no response; followed immediately by ping
    writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).unwrap();
    let ping = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}));
    assert_eq!(ping["id"], 2);
    assert_eq!(ping["result"], json!({}));

    // 3. tools/list
    let tools = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}));
    let tool_names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for expected in [
        "system_info",
        "list_models",
        "download_model",
        "update_models",
        "delete_model",
        "match_batch",
        "sync_song",
        "batch_sync",
        "write_lyrics",
        "check_lyrics",
        "label_singers",
        "inspect_lyrics",
        "realign_lines",
        "edit_lyrics",
        "transcribe_audio",
        "convert_lyrics",
    ] {
        assert!(tool_names.contains(&expected), "missing tool {expected}");
    }

    // 4. resources/list & resources/read
    let res_list = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}));
    assert_eq!(res_list["result"]["resources"].as_array().unwrap().len(), 3);
    let cache_res = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "soloveyko://cache"}}));
    let cache_text = cache_res["result"]["contents"][0]["text"].as_str().unwrap();
    let cache_val: Value = serde_json::from_str(cache_text).unwrap();
    assert_eq!(cache_val["warm"], false);

    // 5. prompts/list & prompts/get
    let prompts = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 6, "method": "prompts/list"}));
    assert_eq!(prompts["result"]["prompts"].as_array().unwrap().len(), 2);
    let prompt_get = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "prompts/get",
        "params": {"name": "batch-sync-folder", "arguments": {"folder": "/tmp/songs"}}
    }));
    assert!(prompt_get["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("/tmp/songs"));

    // 6. tools/call: match_batch, convert_lyrics, edit_lyrics, inspect_lyrics, batch_sync dry-run
    let match_call = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {"name": "match_batch", "arguments": {"paths": [dir]}}
    }));
    assert_eq!(match_call["result"]["isError"], false);
    let match_payload: Value = serde_json::from_str(match_call["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(match_payload["pairs"].as_array().unwrap().len(), 1);

    let conv_call = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "name": "convert_lyrics",
            "arguments": {"path": lyrics_path, "to": "ttml", "outputPath": ttml_path, "language": "en"}
        }
    }));
    assert_eq!(conv_call["result"]["isError"], false);
    assert!(ttml_path.exists());

    let edit_call = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "edit_lyrics",
            "arguments": {
                "path": ttml_path,
                "ops": [{"op": "set_song_info", "title": "MCP Title"}]
            }
        }
    }));
    assert_eq!(edit_call["result"]["isError"], false);
    let insp_call = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {"name": "inspect_lyrics", "arguments": {"path": ttml_path}}
    }));
    let insp_payload: Value = serde_json::from_str(insp_call["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(insp_payload["inspection"]["info"]["title"], "MCP Title");

    let batch_dry = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {
            "name": "batch_sync",
            "arguments": {"paths": [dir], "alignerId": "omni-300m", "separatorId": null, "dryRun": true}
        }
    }));
    assert_eq!(batch_dry["result"]["isError"], false);
    let batch_payload: Value = serde_json::from_str(batch_dry["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(batch_payload["dryRun"], 1);

    let sync_dry = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 15,
        "method": "tools/call",
        "params": {
            "name": "sync_song",
            "arguments": {
                "audio": audio_path,
                "lyricsText": "hello world",
                "alignerId": "omni-300m",
                "separatorId": null,
                "writeFile": false,
                "dryRun": true
            }
        }
    }));
    assert_eq!(sync_dry["result"]["isError"], false);
    let sync_payload: Value = serde_json::from_str(sync_dry["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(sync_payload["dryRun"], true);
    assert!(sync_payload["output"].is_null());

    // Supplied vocals need no separator model, and a stem that isn't there is an error rather than ignored.
    let stem_sync = |id: u64, vocals: &std::path::Path| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "sync_song",
                "arguments": {"audio": audio_path, "vocals": vocals, "lyricsText": "hello world", "alignerId": "omni-300m", "writeFile": false, "dryRun": true}
            }
        })
    };
    assert_eq!(rpc(&mut stdin, &mut reader, stem_sync(16, &audio_path))["result"]["isError"], false);
    let missing_stem = rpc(&mut stdin, &mut reader, stem_sync(17, &dir.join("missing.wav")));
    assert_eq!(missing_stem["result"]["isError"], true);

    // write_lyrics and check_lyrics say what is wrong before any model is loaded.
    let mut tool_error = |id: u64, name: &str, arguments: Value| {
        let reply = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}));
        assert_eq!(reply["result"]["isError"], true, "{reply}");
        reply["result"]["content"][0]["text"].as_str().unwrap().to_string()
    };
    assert!(tool_error(18, "write_lyrics", json!({"audio": audio_path, "language": "klingon"})).contains("klingon"));
    assert!(tool_error(19, "write_lyrics", json!({"audio": dir.join("missing.wav")})).contains("does not exist"));
    assert!(tool_error(20, "write_lyrics", json!({"audio": audio_path, "transcriberId": "omni-1b"})).contains("not a transcriber"));
    assert!(tool_error(21, "check_lyrics", json!({"audio": audio_path, "outputPath": dir.join("fixed.txt")})).contains("apply"));
    assert!(tool_error(22, "check_lyrics", json!({"audio": audio_path, "language": "tr", "transcriberId": "cohere-transcribe"})).contains("doesn't know Turkish"));
    let missing_model = tool_error(23, "check_lyrics", json!({"audio": audio_path, "lyricsText": "hello world", "language": "tr"}));
    assert!(missing_model.contains("models download qwen3-asr"), "{missing_model}");

    // 7. tool execution error sets isError: true
    let missing_file = rpc(&mut stdin, &mut reader, json!({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "tools/call",
        "params": {"name": "inspect_lyrics", "arguments": {"path": dir.join("missing.ttml")}}
    }));
    assert_eq!(missing_file["result"]["isError"], true);

    // 8. unknown JSON-RPC method -> -32601
    let unknown_method = rpc(&mut stdin, &mut reader, json!({"jsonrpc": "2.0", "id": 14, "method": "nonexistent/method"}));
    assert_eq!(unknown_method["error"]["code"], -32601);

    // 9. invalid JSON -> -32700
    writeln!(stdin, "{{not valid json").unwrap();
    stdin.flush().unwrap();
    let mut err_line = String::new();
    reader.read_line(&mut err_line).unwrap();
    let parse_err: Value = serde_json::from_str(&err_line).unwrap();
    assert_eq!(parse_err["error"]["code"], -32700);

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_write_and_check_explain_what_is_missing() {
    let dir = temp_dir("words");
    let audio = dir.join("song.wav");
    fs::write(&audio, b"").unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(bin()).args(args).arg(&audio).env("SOLOVEYKO_MODELS", dir.join("models")).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    assert!(run(&["write"]).contains("models download cohere-transcribe"));
    assert!(run(&["write", "--lang", "tr"]).contains("models download qwen3-asr"));
    assert!(run(&["write", "--lang", "klingon"]).contains("Turkish (tr)"));
    assert!(run(&["check"]).contains("no lyrics"));
    fs::write(dir.join("a song.txt"), "hello world").unwrap();
    assert!(run(&["check"]).contains("a song.txt"), "a guess isn't taken");
    fs::write(dir.join("song.txt"), "hello world").unwrap();
    assert!(run(&["check", "--apply", "-o", "song.lrc"]).contains("\"hello world\" has no time"));
    assert!(run(&["check"]).contains("models download"));
    assert!(run(&["check", "--transcriber", "cohere-transcribe,mdx-voc-ft"]).contains("cohere-transcribe"));

    let _ = fs::remove_dir_all(&dir);
}

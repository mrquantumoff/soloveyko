mod commands;
mod remote;
mod updates;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use soloveyko_core::pipeline::Pipeline;
use soloveyko_core::system;
use tauri::Manager;

pub struct AppState {
    system: system::SystemInfo,
    pipeline: Mutex<Pipeline>,
    downloads: Mutex<HashMap<String, Arc<AtomicBool>>>,
    align_cancel: Arc<AtomicBool>,
    launch_paths: Mutex<Vec<String>>,
    fetch_cancel: Arc<AtomicBool>,
}

pub fn run(launch_paths: Vec<String>) {
    let system = system::detect();
    let pipeline = Pipeline::new(system.clone()).expect("failed to start ONNX Runtime");
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(updates::PendingUpdate::default())
        .manage(AppState {
            system,
            pipeline: Mutex::new(pipeline),
            downloads: Mutex::default(),
            align_cancel: Arc::default(),
            launch_paths: Mutex::new(launch_paths),
            fetch_cancel: Arc::default(),
        })
        .invoke_handler(tauri::generate_handler![
            commands::system_info,
            commands::list_models,
            commands::download_model,
            commands::cancel_download,
            commands::delete_model,
            commands::load_audio,
            commands::load_spectrogram,
            commands::align,
            commands::cancel_align,
            commands::take_launch_paths,
            commands::mcp_integrations,
            commands::set_mcp_integration,
            commands::auto_enable_mcp,
            remote::resolve_link,
            remote::search_youtube,
            remote::fetch_audio,
            remote::cancel_fetch,
            remote::release_audio,
            updates::check_update,
            updates::install_update,
        ])
        .setup(|app| {
            app.manage(remote::Downloads::open(app.handle())?);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while running Soloveyko")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                app.state::<remote::Downloads>().clear(app);
            }
        });
}

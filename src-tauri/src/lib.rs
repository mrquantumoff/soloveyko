mod commands;
mod updates;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use soloveyko_core::pipeline::Pipeline;
use soloveyko_core::system;

pub struct AppState {
    system: system::SystemInfo,
    pipeline: Mutex<Pipeline>,
    downloads: Mutex<HashMap<String, Arc<AtomicBool>>>,
    align_cancel: Arc<AtomicBool>,
    launch_paths: Mutex<Vec<String>>,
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
            updates::check_update,
            updates::install_update,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Soloveyko");
}

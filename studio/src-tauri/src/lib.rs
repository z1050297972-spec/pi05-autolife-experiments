use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent};

struct BackendChild(Mutex<Option<Child>>);

fn backend_is_listening() -> bool {
    TcpStream::connect_timeout(
        &"127.0.0.1:8765".parse().unwrap(),
        Duration::from_millis(150),
    )
    .is_ok()
}

fn locate_repo_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("PI05_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.is_dir() {
            return p;
        }
    }
    // Compile-time manifest dir is <repo>/studio/src-tauri
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo) = manifest.parent().and_then(|p| p.parent()) {
        if repo.join("studio").join("backend").is_dir() {
            return repo.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn spawn_backend() -> Option<Child> {
    if backend_is_listening() {
        return None;
    }
    let repo_root = locate_repo_root();
    let py_bin = std::env::var("PI05_PYTHON_BIN")
        .unwrap_or_else(|_| "/home/shawn/miniconda3/envs/lerobot/bin/python".to_string());

    let mut cmd = Command::new(&py_bin);
    cmd.args(["-m", "studio.backend.server", "--host", "127.0.0.1", "--port", "8765"])
        .current_dir(&repo_root)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
        .env_remove("PYTHONPATH")
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

    cmd.spawn().ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let child = spawn_backend();
    // Wait briefly so initial webview load hits a live API
    if child.is_some() {
        for _ in 0..25 {
            if backend_is_listening() {
                break;
            }
            std::thread::sleep(Duration::from_millis(120));
        }
    }

    let app = tauri::Builder::default()
        .manage(BackendChild(Mutex::new(child)))
        .build(tauri::generate_context!())
        .expect("error while building π0.5 AutoLife Studio");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendChild>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut proc) = guard.take() {
                        let _ = proc.kill();
                        let _ = proc.wait();
                    }
                }
            }
        }
    });
}

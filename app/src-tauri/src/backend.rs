//! Starts the Python evaluation backend, hands its address to the interface, and stops it on exit.
//!
//! The two processes share one pipe: the app writes a random key to the backend's stdin and keeps the pipe
//! open. When the app ends for any reason, the pipe closes and the backend shuts itself and its engines
//! down, so nothing is left holding VRAM.

use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

const STOP_TIMEOUT: Duration = Duration::from_secs(12);

#[derive(Clone, Serialize)]
pub struct Connection {
    port: u16,
    key: String,
}

/// One line of the backend's stdout.
#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "lowercase")]
enum Message {
    Ready { port: u16 },
    Error { message: String },
}

#[derive(Clone)]
pub struct Backend(Arc<Shared>);

struct Shared {
    outcome: Mutex<Option<Result<Connection, String>>>,
    decided: Condvar,
    process: Mutex<Option<(Child, Option<ChildStdin>)>>,
}

impl Backend {
    /// `app_data` is the folder that the system keeps for this app and this user.
    pub fn start(app_data: PathBuf) -> Self {
        let shared = Arc::new(Shared {
            outcome: Mutex::new(None),
            decided: Condvar::new(),
            process: Mutex::new(None),
        });
        let worker = shared.clone();
        thread::spawn(move || {
            let outcome = launch(&worker, &app_data);
            *worker.outcome.lock().unwrap() = Some(outcome);
            worker.decided.notify_all();
        });
        Self(shared)
    }

    pub fn wait(&self) -> Result<Connection, String> {
        let outcome = self.0.outcome.lock().unwrap();
        let outcome = self.0.decided.wait_while(outcome, |o| o.is_none()).unwrap();
        outcome.clone().unwrap()
    }

    pub fn stop(&self) {
        let Some((mut child, stdin)) = self.0.process.lock().unwrap().take() else {
            return;
        };
        drop(stdin); // the signal to shut down
        let deadline = Instant::now() + STOP_TIMEOUT;
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn launch(shared: &Shared, app_data: &Path) -> Result<Connection, String> {
    let parts = Parts::find(app_data).ok_or(
        "The evaluation backend is missing. Install CAS Model Lab again. If you run it from source, run `uv sync` in the backend folder.",
    )?;
    let key = random_key()?;
    let logs = parts.data.join("logs");
    fs::create_dir_all(&logs)
        .map_err(|e| format!("Model Lab can't write to {}: {e}", logs.display()))?;
    let log_path = logs.join("backend-start.txt");
    let log = fs::File::create(&log_path)
        .map_err(|e| format!("Model Lab can't write to {}: {e}", logs.display()))?;

    let mut command = Command::new(&parts.python);
    command
        // Isolated from other Pythons on this computer, and without writing cache files beside the program.
        .args(["-I", "-B", "-X", "utf8", "-m", "modellab", "--data-dir"])
        .arg(&parts.data)
        .args(["serve", "--managed"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().map_err(|e| {
        format!(
            "{} could not be started: {e}. Install CAS Model Lab again.",
            parts.python.display()
        )
    })?;

    let mut stdin = child.stdin.take().expect("stdin is piped");
    let stdout = child.stdout.take().expect("stdout is piped");
    let greeting = serde_json::json!({ "key": key }).to_string() + "\n";
    let sent = stdin
        .write_all(greeting.as_bytes())
        .and_then(|()| stdin.flush());
    *shared.process.lock().unwrap() = Some((child, Some(stdin)));
    if sent.is_err() {
        return Err(failure(&log_path));
    }

    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        match serde_json::from_str(&line) {
            Ok(Message::Ready { port }) => return Ok(Connection { port, key }),
            Ok(Message::Error { message }) => return Err(message),
            Err(_) => continue, // something a library printed
        }
    }
    Err(failure(&log_path))
}

/// The backend ended without saying why. Its last line of output usually does.
fn failure(log: &Path) -> String {
    let text = fs::read_to_string(log).unwrap_or_default();
    let last = text.lines().rev().find(|line| !line.trim().is_empty());
    match last {
        Some(line) => format!(
            "The evaluation backend stopped while starting: {}",
            line.trim()
        ),
        None => format!(
            "The evaluation backend stopped while starting. See {}.",
            log.display()
        ),
    }
}

fn random_key() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| format!("No random numbers are available: {e}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn program_folder() -> Option<PathBuf> {
    Some(env::current_exe().ok()?.parent()?.to_path_buf())
}

fn bundled_python(folder: &Path) -> PathBuf {
    folder.join("python").join(if cfg!(windows) {
        "python.exe"
    } else {
        "bin/python3"
    })
}

/// The portable edition brings a data folder beside the program, and everything it saves stays in there.
pub fn portable_data() -> Option<PathBuf> {
    let here = program_folder()?;
    let data = here.join("data");
    (bundled_python(&here).is_file() && data.is_dir()).then_some(data)
}

/// Where the backend's Python and the data folder are.
struct Parts {
    python: PathBuf,
    data: PathBuf,
}

impl Parts {
    /// A finished build has Python beside the program. During development it is in `backend/.venv`, in a
    /// folder above the program. MODELLAB_ROOT names that folder directly.
    fn find(app_data: &Path) -> Option<Self> {
        let chosen = env::var_os("MODELLAB_DATA_DIR").map(PathBuf::from);
        let here = program_folder()?;
        let python = bundled_python(&here);
        if python.is_file() {
            let data = chosen
                .or_else(portable_data)
                .unwrap_or_else(|| app_data.join("data"));
            return Some(Self { python, data });
        }
        let start = env::var_os("MODELLAB_ROOT").map_or(here, PathBuf::from);
        let inside_venv = if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        };
        start.ancestors().find_map(|folder| {
            let python = folder.join("backend").join(".venv").join(inside_venv);
            python.is_file().then(|| Self {
                python,
                data: chosen.clone().unwrap_or_else(|| folder.join("data")),
            })
        })
    }
}

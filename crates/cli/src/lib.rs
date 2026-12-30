// The MCP tool definitions are one large `json!`.
#![recursion_limit = "256"]

pub mod cli;
pub mod integrations;
pub mod mcp;
pub mod singers;
pub mod words;

pub use cli::run_from_args;

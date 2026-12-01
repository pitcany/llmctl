// Keep the pre-cutover executable name as a native compatibility entrypoint.
// Both binaries compile the same CLI, including its daemon/bridge behavior;
// neither executable resolves or launches the other through PATH.
include!("main.rs");

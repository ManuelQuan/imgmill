/// Safety policy controlling file output writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OutputPolicy {
    /// Whether overwriting an existing non-input output file is permitted (default: `false`).
    ///
    /// Even when `overwrite` is `true`, writing to the same file as the input is forbidden.
    pub overwrite: bool,
}

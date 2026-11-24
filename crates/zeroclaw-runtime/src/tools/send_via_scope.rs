//! Withholds `send_via` from registries that own no channel map.

use crate::tools::scoped::ScopedToolRegistry;

/// The name `SendViaTool` registers under.
const SEND_VIA: &str = "send_via";

/// Drops `send_via` from the registry of an independent delegate target.
///
/// The builder keeps only the assembled registry and discards the late-bound
/// channel handles that registry construction returns, so the tool's channel
/// map stays empty. Every call that names a `target` then fails, and an
/// immediate send requires one. That leaves a modality-only routing call as the
/// single form that can succeed: when the call runs on a channel turn's task,
/// it writes into that turn's `TURN_ROUTING` handle and restyles the turn's own
/// reply, from an agent running under its own risk profile.
///
/// Seeding the registry with the live channel map is what would make its own
/// `send_via` real; until then the tool has nothing it could honour. A bounded
/// delegate is different: it reuses the caller's tools, and with them the
/// caller's `SendViaTool` and its real channel map. A nested SOP step is
/// different too: its assembler seeds the step agent's channel handles, so its
/// `send_via` resolves against a real map and stays registered.
pub(crate) fn withhold_send_via(registry: &mut ScopedToolRegistry) {
    registry.retain(|tool| tool.name() != SEND_VIA);
}

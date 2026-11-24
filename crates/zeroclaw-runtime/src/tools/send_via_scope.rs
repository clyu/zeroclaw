//! Keeps an agent that runs inside another agent's turn from steering that
//! turn's reply with `send_via`.

use crate::tools::scoped::ScopedToolRegistry;
use crate::tools::{TURN_ROUTING, TurnRoutingHandle};
use std::future::Future;
use tokio::task::futures::TaskLocalFuture;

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
///
/// This removes the tool by name only. A skill alias or `execute_pipeline`
/// holds its own reference to it, which [`isolate_turn_routing`] covers.
pub(crate) fn withhold_send_via(registry: &mut ScopedToolRegistry) {
    registry.retain(|tool| tool.name() != SEND_VIA);
}

/// Runs a nested agent loop, hiding the enclosing turn's reply routing from it
/// when `isolate` is set.
///
/// A nested loop is awaited on the task of the turn that started it, so it
/// inherits that turn's `TURN_ROUTING`: a `send_via` call without a `body` would
/// restyle or redirect the whole reply of the enclosing turn. Set `isolate` for
/// a loop that runs as an agent in its own right (an independent delegate, a
/// re-assembled SOP step). `send_via` then reports that there is no reply to
/// route, and an immediate send still works wherever the channel map is real.
///
/// Returns the `TaskLocalFuture` itself, not an `async fn`, so the large loop
/// future is not copied into one more coroutine frame.
pub(crate) fn isolate_turn_routing<F: Future>(
    isolate: bool,
    future: F,
) -> TaskLocalFuture<Option<TurnRoutingHandle>, F> {
    let routing = if isolate {
        None
    } else {
        TURN_ROUTING.try_with(Clone::clone).ok().flatten()
    };
    TURN_ROUTING.scope(routing, future)
}

/// Runs `f` as [`isolate_turn_routing`] runs an isolated loop, for building the
/// prompt of such a loop: `send_via` describes itself by whether there is a
/// reply to route.
pub(crate) fn without_turn_routing<R>(f: impl FnOnce() -> R) -> R {
    TURN_ROUTING.sync_scope(None, f)
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::security::SecurityPolicy;
    use crate::tools::SendViaTool;
    use async_trait::async_trait;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use zeroclaw_api::model_provider::{
        ChatMessage, ChatRequest, ChatResponse, ModelProvider, ToolCall,
    };
    use zeroclaw_config::multi_agent::PeerGroupConfig;

    /// A `send_via` without channels: only a modality-only call can succeed.
    pub(crate) fn send_via_without_channels() -> SendViaTool {
        SendViaTool::new(
            Arc::new(SecurityPolicy::default()),
            Arc::default(),
            Arc::new(HashMap::<String, PeerGroupConfig>::new),
        )
    }

    /// Answers its first request with one modality-only call of `tool` and any
    /// later one with text. Clones share the record of the requests.
    #[derive(Clone)]
    pub(crate) struct VoiceRoutingProvider {
        tool: &'static str,
        requests: Arc<Mutex<Vec<Vec<ChatMessage>>>>,
    }

    impl VoiceRoutingProvider {
        pub(crate) fn calling(tool: &'static str) -> Self {
            Self {
                tool,
                requests: Arc::default(),
            }
        }

        /// The system prompt the loop sent.
        pub(crate) fn system_prompt(&self) -> String {
            self.requests.lock().unwrap()[0][0].content.clone()
        }

        /// What the loop reported back for the call.
        pub(crate) fn call_result(&self) -> String {
            let requests = self.requests.lock().unwrap();
            assert_eq!(requests.len(), 2, "one request to call, one to finish");
            let result = requests[1].iter().find(|message| message.role == "tool");
            result.expect("the call was answered").content.clone()
        }
    }

    #[async_trait]
    impl ModelProvider for VoiceRoutingProvider {
        async fn chat_with_system(
            &self,
            _system_prompt: Option<&str>,
            _message: &str,
            _model: &str,
            _temperature: Option<f64>,
        ) -> anyhow::Result<String> {
            Ok("unused".into())
        }

        async fn chat(
            &self,
            request: ChatRequest<'_>,
            _model: &str,
            _temperature: Option<f64>,
        ) -> anyhow::Result<ChatResponse> {
            let mut requests = self.requests.lock().unwrap();
            requests.push(request.messages.to_vec());
            let first = requests.len() == 1;
            Ok(ChatResponse {
                text: (!first).then(|| "done".into()),
                tool_calls: first
                    .then(|| ToolCall {
                        id: "call_1".into(),
                        name: self.tool.into(),
                        arguments: r#"{"modality":"voice"}"#.into(),
                        extra_content: None,
                    })
                    .into_iter()
                    .collect(),
                usage: None,
                reasoning_content: None,
            })
        }
    }

    impl zeroclaw_api::attribution::Attributable for VoiceRoutingProvider {
        fn role(&self) -> zeroclaw_api::attribution::Role {
            zeroclaw_api::attribution::Role::Provider(
                zeroclaw_api::attribution::ProviderKind::Model(
                    zeroclaw_api::attribution::ModelProviderKind::Custom,
                ),
            )
        }

        fn alias(&self) -> &str {
            "VoiceRoutingProvider"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::send_via_without_channels;
    use super::*;
    use std::sync::Arc;
    use zeroclaw_api::tool::Tool;

    /// Whether a modality-only `send_via` call was accepted.
    async fn routes(isolate: bool) -> bool {
        let tool = send_via_without_channels();
        let call = tool.execute(serde_json::json!({"modality": "voice"}));
        isolate_turn_routing(isolate, call).await.unwrap().success
    }

    #[tokio::test]
    async fn only_an_unisolated_loop_reaches_the_enclosing_turns_routing() {
        let routing = TurnRoutingHandle::default();
        TURN_ROUTING
            .scope(Some(Arc::clone(&routing)), async {
                assert!(!routes(true).await);
                assert!(!without_turn_routing(|| {
                    TURN_ROUTING.with(Option::is_some)
                }));
                assert_eq!(routing.lock().unwrap().len(), 0);

                assert!(routes(false).await);
                assert_eq!(routing.lock().unwrap().len(), 1);
            })
            .await;
    }

    #[tokio::test]
    async fn an_unisolated_loop_outside_a_turn_has_nothing_to_route() {
        assert!(!routes(false).await);
    }
}

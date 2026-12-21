# Soleon Agent Toolkit — Tool Reference

The `soleon` MCP server exposes the Soleon platform's admin capabilities
as governed MCP tools. Tools are implemented server-side (agent-infra `lambda/mcp_server/`)
and discovered live by any connected MCP client — installing this plugin gives you every
tool the server publishes, automatically.

**What you see depends on who you are:** the server lists tools according to the caller's
permissions, so a person with fewer permissions may see fewer tools than this page lists.
This page was checked against the lists the dev and production servers returned to a
platform admin on 2026-12-04. To see your own list, run
`python3 plugins/soleon/scripts/soleon_call.py --list` (add
`--server-url https://oppizi.mcp.soleon.ai/mcp` for the production system).

**Authentication:** every tool requires a Soleon Cognito bearer token, verified by the
server. Access follows platform roles (platform admins see everything; members see the
agents they hold a role on). Many reads are platform-admin only.

**Dev and production systems differ:** the production server (`https://oppizi.mcp.soleon.ai/mcp`)
lists 281 tools. The dev server (`https://oppizi.mcp-dev.soleon.ai/mcp`) leaves out the ones
marked *production server only* below. Every other tool, and every tool description,
is the same on both.

## Current tools (281)

### Agents — find, read and look after

| Tool | What it does |
|---|---|
| `list_agents` | List the agents you can see in an application environment (default `dev`), with slug, name, model, visibility, channels, tags, version, deploy status and capability counts. |
| `get_agent` | One agent's configuration summary by slug, plus `endpointId`, channel bindings, tags, `editAccess` and `visibility`. |
| `get_agent_config` | The agent's **deployed** soul, config.json and schedules from the deployed S3 artifact. The answer carries a bearer token: never save or paste it. |
| `get_agent_document` | One complete picture of an agent in the flat editor document shape every draft tool edits; `include` picks `effective` (published plus your draft), `published` or `draft`. |
| `get_agent_skills` | One agent's deployed skills: id, enabled state, package file names (`content_mode` `full` adds the SKILL.md text). |
| `get_agent_icon_picture` | A ready-made picture of an agent's icon, for showing the agent outside Soleon. |
| `create_agent` | Create a new agent on the dev tier, seeded from the platform template (optionally with your soul and description). |
| `private_deploy_agent` | Create a private, owner-only agent from a validated request body the deploy-agent plugin produced (dev tier only). |
| `duplicate_agent` | Copy an existing agent under a new slug on the server: soul, skills and their files, tools with their overrides, and more. |
| `delete_agent` | Delete an agent (cascades to promoted tiers; removes Slack app, secrets, config, guardrail, registry rows). Owner or platform admin only. |
| `update_agent_profile` | Update presentation metadata — avatar icon and colour, description, visibility — with no deploy (dev tier). |
| `set_agent_active_development` | Activate or deactivate an agent in dev, at once; a deactivated agent answers every channel with its inactive message. |
| `set_agent_active_production` | The same for staging or prod (`app_env`) — changes what live users reach. *Production server only.* |
| `set_agent_archived_everywhere` | Archive or restore an agent: archiving deactivates it in every environment, production included. *Production server only.* |
| `list_agent_collaborators` | The role grants on an agent: sub, email, role, granted by, granted at. |
| `set_agent_collaborator` | Grant or change a user's role on an agent (viewer, editor and the other roles the app offers). |
| `revoke_agent_collaborator` | Remove a user's role on an agent, in every tier at once. |
| `transfer_agent_ownership` | Make another person the owner of an agent (current owner or platform admin only). |
| `set_edit_access` | Set an agent's collaboration mode: `public` (every signed-in member can view it) or `private`. |
| `set_agent_chat_access` | Set who may chat with an agent in one environment (the app's Channels window). |
| `set_agent_identity_tracking` | Turn the agent's "Track user identities" switch on or off (one value for the whole agent). |

### Drafts, deploys and versions

| Tool | What it does |
|---|---|
| `get_agent_draft` | Fetch your per-user edit draft for an agent, plus the `draftEtag` concurrency token. |
| `update_agent_draft` | Save your whole edit draft **without deploying** (dev tier), with `expected_updated_at` conflict protection. |
| `patch_agent_draft` | Change only the fields you name in your draft; everything you leave out stays as it is. |
| `delete_agent_draft` | Discard your edit draft — yours only; the deployed config is untouched. |
| `diff_agent_draft` | What would change if your draft deployed: a per-field comparison of the draft against the published agent. |
| `validate_agent_draft` | Run the deploy checks over your draft without deploying or writing anything. |
| `deploy_agent_draft` | Deploy your staged draft to the dev tier through the full deploy pipeline; clears the draft on success. |
| `sync_draft_test_chat` | Load your draft (or the published config) into the test-chat sandbox and reset its session, so the next test message runs it. |
| `promote_agent_to_staging` | Promote an agent's config from dev to staging — version-bound; a change since your read is a 409 to review again. |
| `promote_agent_to_production` | Promote an agent's config from staging to prod — changes what production users talk to. *Production server only.* |
| `revert_agent_version` | Roll an agent back to a previously published version, as a new head version (history is kept). |
| `list_versions` | The published version lineage of an agent or custom MCP server, plus what each environment runs. The answer carries a bearer token. |
| `get_version_diff` | Compare two versions — version ids or environment names (e.g. from `prod` to `dev`); summary or full patches. |

### Draft editing — soul, skills, model and behaviour

Every tool in this section changes only your DRAFT on the dev tier. Nothing goes live
until `deploy_agent_draft`.

| Tool | What it does |
|---|---|
| `get_agent_soul_sections` | List the markdown sections of the draft soul (heading, level, line range, size) without sending the soul itself. |
| `edit_agent_soul` | Edit the draft soul by section (`replace_section` and other modes) or replace all of it. |
| `put_agent_skill` | Create or replace one skill without re-sending the others. |
| `delete_agent_skill` | Remove one skill (its files are deleted at deploy). |
| `set_agent_skill_enabled` | Turn one skill on or off without re-sending its body. |
| `stage_skill_file` | Get an upload slot for one skill file too large to send inline with `put_agent_skill`. |
| `get_sandbox_script_rules` | The rules for writing a Python script that runs in Soleon's code-execution sandbox. Read before writing a skill script. |
| `set_agent_model` | Change the agent's model (a Bedrock model id from the model catalogue). |
| `set_agent_decision_model` | Change the agent's decision model, the one its loop decisions, portal checks and guardrail review use. |
| `set_agent_turn_checks` | Turn "Check each turn" on or off: whether the decision model checks each turn before it starts. |
| `patch_agent_loop` | Change named agent-loop fields: effort, loop dimensions and related settings. |
| `set_loop_dimension` | Pin one loop axis (thinking, planning, workers, fan-out and others) without changing the rest. |
| `set_loop_budget` | Set token ceilings: per message, per user per day, agent total per day. |
| `set_agent_memory` | Change settings on the agent's Memory tab (pass only what changes). |
| `set_group_chat` | Turn group chats on or off and set how eagerly the agent responds in them. |
| `set_user_schedules_enabled` | Allow or forbid end users to create their own schedules on this agent. |

### Draft editing — tools, subagents and workflows

| Tool | What it does |
|---|---|
| `set_agent_tool` | Attach or reconfigure one tool ref on the draft without re-sending the tools list. |
| `remove_agent_tool` | Detach one tool ref from the draft (its approval and override settings are lost). |
| `attach_mcp_server` | Attach a Tool Library integration or a custom MCP server to the draft (read and write refs). |
| `detach_mcp_server` | Detach an MCP server from the draft (both refs and their overrides). |
| `set_mcp_server_tools` | Enable or disable many upstream tools of one attached MCP server in a single call. |
| `set_agent_upstream_override` | Change one upstream tool's per-agent setting inside a collapsed MCP server ref (for example, require approval for it). |
| `set_subagent_mode` | Switch one MCP server between collapsed (tools behind a read/write wrapper, the default) and direct. |
| `set_subagent_model` | Set or clear the model the read/write wrapper for one tool ref runs on. |
| `set_subagent_prompt` | Set or clear the system prompt of the read/write wrapper for one tool ref. |
| `attach_knowledge_base` | Give the draft a knowledge base to search (adds its `kb_{slug}_read` tool ref). |
| `detach_knowledge_base` | Remove a knowledge base from the draft. |
| `attach_portal` | Give the draft a data portal (adds its `portal_{slug}_read` tool ref). |
| `detach_portal` | Remove a data portal from the draft. |
| `list_agent_subagents` | List the agent's inline subagents and workflows from the draft, or from what is published when there is no draft. |
| `put_agent_subagent` | Create or replace one inline subagent without re-sending the others. |
| `remove_agent_subagent` | Remove one inline subagent (refused while a workflow still names it). |
| `put_agent_workflow` | Create or replace one workflow, which composes two or more of the agent's inline subagents. |
| `remove_agent_workflow` | Remove one workflow (the subagents it used are untouched). |
| `set_subagent_delegation` | Set how deep inline subagents may hand work to other subagents (1 to 3). |

### Draft editing — guardrails

| Tool | What it does |
|---|---|
| `patch_agent_guardrails` | Change only the named guardrail fields on the draft. |
| `set_guardrail_filter` | Change one guardrail filter (content, topic, word or personal-data filter). |
| `set_guardrail_regex` | Add or replace one regex filter (block or anonymize). |
| `remove_guardrail_regex` | Remove one regex filter by id. |

### Automations

| Tool | What it does |
|---|---|
| `list_agent_automations` | The automations (schedules and Event automations) on the agent's draft. |
| `put_agent_automation` | Create or replace one automation on the draft (goes live at deploy). |
| `delete_agent_automation` | Remove one automation from the draft. |
| `set_automation_paused` | Pause or resume one automation on the draft without touching its prompt or schedule. |
| `list_automation_events` | The events an Event automation can use (the app's Event Library). |
| `resolve_people` | Turn email addresses into the person ids an automation's recipients field takes (always includes `me`). |
| `run_automation_now` | Run one automation now, in dev, as its next scheduled run would. |
| `list_automation_runs` | The runs of an agent's automations in one environment, newest first. |
| `get_automation_run` | One automation run: its state, why it failed or is held for review, delivery issues and the actions it took. |
| `list_automation_groups` | The group chats an agent is in, to send a group automation to. |
| `create_group_automation_development` | Send an automation to a group chat on the agent in dev; live at once. |
| `list_user_automations` | An agent's user automations — the ones each person owns, not the agent's own. |
| `create_user_automation_development` | Create a user automation for one person in dev; live at once. |
| `update_user_automation_development` | Change one user automation in dev, in place; live at once. |
| `delete_user_automation_development` | Delete one user automation in dev; it stops at once. |
| `create_user_automation_production` | Create a user automation in staging or prod; runs for live users at once. *Production server only.* |
| `update_user_automation_production` | Change one user automation in staging or prod. *Production server only.* |
| `delete_user_automation_production` | Delete one user automation in staging or prod. *Production server only.* |

### Evals

| Tool | What it does |
|---|---|
| `list_standard_evals` | The standard evals (test cases) on the agent's draft: id, name, enabled, a one-line summary. |
| `get_standard_eval` | One standard eval from the draft, exactly as stored. |
| `put_standard_eval` | Create or replace one standard eval on the draft. |
| `delete_standard_eval` | Remove one standard eval from the draft. |
| `set_eval_criterion` | Add or reword one eval criterion (session or request level) on the draft. |
| `remove_eval_criterion` | Remove one eval criterion from the draft. |
| `set_eval_scoring` | Tune online-eval scoring on the draft: how often each level is scored and the judge's effort. |
| `run_eval_checks` | Start a small eval run (at most 5 agent runs: evals × repeats), single or side by side, against draft, deployed or past versions. Every case costs a full agent session. |
| `run_eval_suite` | The same run without the cap: the full list before a release. |
| `get_eval_run` | One eval run's detail by run id; poll while status is `running`. The answer carries a bearer token. |
| `list_eval_runs` | An agent's eval runs, newest first, with side tallies and the trend. |
| `get_eval_artifact` | One stored artifact of one eval in a run: the agent's reply, the judge's answer, or another stored part. |
| `list_scored_sessions` | An agent's LLM-judge eval scores grouped by session (newest first, cursor-paginated). |
| `get_session_eval_detail` | The eval score rows for one trace session, grouped by level and item. |
| `get_eval_scoreboard` | An agent's eval scoreboard over the last N days: headline score, counts, issue tags. |

### Conversations, failures and usage

| Tool | What it does |
|---|---|
| `list_trace_sessions` | List trace sessions (newest first, cursor-paginated), filterable by agent slug or user namespace, in one environment. |
| `get_trace_session` | One trace session end to end: META plus its turns and steps. |
| `get_trace_turn` | One turn of a trace session: the turn and its steps (model calls, tool calls, helper calls). |
| `get_trace_payload` | The full text of one trace field that came back as a `__payloadRef__` reference. |
| `get_chat_transcript` | What was said in an agent chat, oldest turn first: each turn's message, reply, status and eval score. |
| `list_failures` | Recent failure events for an environment, optionally filtered by agent slug. |
| `get_usage_summary` | Usage over the last N days: sessions, tokens, durations, per-agent and per-channel splits, daily buckets. |
| `get_cost_summary` | Metered model usage over the last N UTC days, in credits (one credit is one cent). |

### Local agent emulation (AHP-889)

| Tool | What it does |
|---|---|
| `list_agent_tools` | The tools this agent's session registers — name, description, input schema, whether a human must approve it, and whether it acts on the agent workspace or an external system. Runs on your dev draft test-chat session; the result carries `tracesUrl`. |
| `call_agent_tool` | Run ONE of the agent's registered tools on the platform with your own credentials and the agent's tool policy, as the Test Chat would. Approval-gated tools refuse until `approved=true`. |
| `call_approved_agent_tool` | The same call for a tool marked "requires approval", sent as approved: only after the person said yes to this exact call. *Production server only.* |
| `call_agent_tools` | Run several of the agent's tools together (1 to 16), the way the agent's own loop runs the calls of one step. |
| `get_agent_tool_result` | Poll a pending local-control call by `call_id` until it is done. Only your own calls are visible. |
| `get_agent_system_prompt` | The system prompt the platform builds for YOU on this agent, from your draft (else the deployed dev config). |
| `get_agent_turn_start` | What the agent's own loop adds at the start of a platform turn, so a local run starts its turn the same way. |
| `check_agent_progress` | Ask whether a local turn should send the person a progress message now, as the platform asks for a live turn. Nothing is posted anywhere. |
| `record_agent_turn` | Finish ONE local turn on the platform trace so it reads like a conversation. The plugin's SubagentStop hook sends it. |
| `get_eval_judge_prompt` | Render the platform's LLM-judge prompt for one standard eval and a transcript you produced locally. |
| `get_agent_workspace_archive` | A 15-minute download link for YOUR workspace with this agent, as a zip, for a read-only local copy. |

These tools exist so a Claude Code session can RUN a Soleon agent locally: the
reasoning happens on your machine, every tool executes on the platform. They ride
the `soleon-mcp/agent.invoke` consent scope except the judge prompt (`eval.read`);
an agent you cannot chat with answers not-found. The `soleon` plugin's `/pull-agent`
skill drives them — you rarely call them by hand.

### Channels

| Tool | What it does |
|---|---|
| `list_channel_catalogue` | The channel-type catalogue (slack, talkjs, …) with credential schemas and webhook URL templates. |
| `list_channel_instances` | The platform's channel instances with probe status (credential values never returned). |
| `get_channel_instance` | One channel instance by its `ci_…` id: name, type, probe status, workspace and app identity. |
| `get_agent_channels` | One agent's channel bindings in one environment, the instances it could bind to, and each lemlist binding's campaign matchers. |
| `bind_agent_channel_development` | Bind an agent to a channel instance on dev (deploy mode passive or instant). |
| `bind_agent_channel_production` | The same on staging or prod. *Production server only.* |
| `unbind_agent_channel_development` | Unbind an agent from a channel instance on dev (deploy mode passive or instant). |
| `unbind_agent_channel_production` | The same on staging or prod. *Production server only.* |
| `set_agent_channel_matchers_development` | Replace the campaign matchers on an existing lemlist binding on dev without unbinding it. |
| `set_agent_channel_matchers_production` | The same on staging or prod. *Production server only.* |

### Tool Library

| Tool | What it does |
|---|---|
| `get_tool_policy` | Read a Tool Library policy: the platform-wide settings for one integration that every agent using it inherits. Admin only. |
| `patch_tool_policy_development` | Change a Tool Library policy on dev, field by field: it changes every dev agent that uses the integration. |
| `patch_tool_policy_everywhere` | The same policy change in every environment, production included. *Production server only.* |
| `set_tool_argument_binding_development` | Bind or unbind one argument of one Library tool to a field of the calling channel or agent, on dev. |
| `set_tool_argument_binding_everywhere` | The same binding in every environment, production included. *Production server only.* |

### Custom MCPs

| Tool | What it does |
|---|---|
| `list_custom_mcp_servers` | The custom MCP servers in an environment: name, status, version, draft presence, tool counts. |
| `get_custom_mcp_server` | One server by slug: pointer metadata, draft overlay, published tool definitions. |
| `create_custom_mcp_server` | Create a new empty, inactive tool server (the slug is its permanent identity). |
| `clone_custom_mcp_server` | Duplicate a server into a new unpublished one — tools AND governance travel with the copy. |
| `update_custom_mcp_draft` | Save changes to a server's draft **without publishing**. |
| `upsert_custom_mcp_tool` | Add or replace ONE tool on a server's draft, leaving the others as they are. |
| `discard_custom_mcp_draft` | Throw away a server's unpublished draft changes in one environment. |
| `generate_tool_code` | Generate a tool's Python `execute()` body from a plain-language prompt. |
| `test_custom_mcp_tool` | Run one tool against the live test runtime (draft tools included); write-capable tools need `confirmed_writes=true`. Platform admins only. |
| `diagnose_custom_mcp_failure` | Diagnose a failing tool test — pass the errored `test_custom_mcp_tool` response body as it came back. |
| `publish_custom_mcp_development` | Publish a server's draft as the next version on dev. Platform admins only. |
| `publish_custom_mcp_production` | The same publish for staging or prod. *Production server only.* |
| `promote_custom_mcp_to_staging` | Promote a server from dev to staging — version-bound. |
| `promote_custom_mcp_to_production` | Promote a server from staging to prod — version-bound. *Production server only.* |
| `set_custom_mcp_lifecycle_development` | Activate or deactivate a server on dev (deactivation deletes nothing). |
| `set_custom_mcp_lifecycle_production` | The same on staging or prod. *Production server only.* |
| `list_custom_mcp_connections` | The data-source connections in an environment (credentials never returned — auth type only). |
| `get_custom_mcp_connection` | One data-source connection: name, type, Base URL, auth type and its cached OpenAPI summary. |
| `update_custom_mcp_connection_everywhere` | Fix a REST connection: its name, Base URL or related settings, in every environment that uses it. *Production server only.* |

### Knowledge

| Tool | What it does |
|---|---|
| `list_knowledge_bases` | The knowledge bases in an environment (metadata only). |
| `get_knowledge_base` | One knowledge base's metadata, including its promotion mode and promoted version. |
| `create_knowledge_base` | Create a new empty knowledge base (the slug names the agent-facing `kb_{slug}_*` tools). |
| `list_kb_pages` | A knowledge base's wiki pages: path, title, kind, last modified, contributing sources. |
| `get_kb_page` | Read one wiki page: markdown body and etag. |
| `put_kb_page` | Write one wiki page (full replacement) with `expected_etag` stale-write protection. |
| `search_knowledge_base` | Search a knowledge base the way its agents do (keyword and meaning, graded hits). |
| `list_kb_sources` | A knowledge base's sources with their ingestion status (`staged` means not ingested yet). |
| `add_kb_source` | Add a source (url, text, mcp, file) and queue its ingestion, or store it as staged with `ingest=false`. |
| `get_kb_source` | One source's config row — plus, behind flags, the raw content and the extraction log. |
| `manage_kb_source` | Change a source's config or schedule and/or run its ingestion again. |
| `delete_kb_source` | Delete one source, its stored files and its share of the wiki pages. |
| `ingest_kb_sources` | Start ingestion of staged sources (on the platform, or locally with `local=true`). |
| `local_kb_ingest` | Drive a local ingestion started with `ingest_kb_sources(local=true)`: answer its model requests and extraction jobs. |
| `manage_kb_watch` | Manage polled S3 bucket-watch sources: list, create, update, run now (deletion stays UI-only). |
| `kb_lint` | Drive the knowledge-base quality check: run it, read its state, and accept, reject or edit its findings. |
| `kb_versions` | Read a knowledge base's change history (read-only — restoring stays UI-only). |
| `set_kb_promotion_mode` | Set a knowledge base's promotion to Automatic or Manual. |
| `promote_kb_version` | Promote a version of a Manual knowledge base to Staging or Production. |

### Data portals

| Tool | What it does |
|---|---|
| `list_portals` | The data portals in an environment you may read: slug, name, status, current version. |
| `get_portal` | One data portal: its pointer, saved draft and published version (or one named version). |
| `create_portal` | Create an empty data portal in dev. |
| `update_portal_draft` | Edit a portal's draft in dev (agents keep using the published version). |
| `discard_portal_draft` | Throw away a portal's saved draft in dev. |
| `publish_portal` | Publish a portal's draft in dev as its next version. |
| `set_portal_status` | Turn a portal on (its agents can use it) or off. |
| `preview_portal_table` | Look at one of a portal's tables: sample rows and stored dimension values. |
| `run_portal_example` | Run one of a portal's examples against its draft (else its published version). |
| `ask_portal` | Ask a portal a question in plain words, answered the way an agent's portal tools answer it. |
| `preview_portal_promotion` | See what promoting a portal to the next environment would change. |
| `promote_portal_to_staging` | Promote a portal from dev to staging. |
| `promote_portal_to_production` | Promote a portal from staging to prod — changes what production agents query. *Production server only.* |
| `delete_portal` | Delete a portal from one environment, dev or staging. |

### Tags

The tag list is one list shared by agents and Business Center tickets.

| Tool | What it does |
|---|---|
| `list_tags` | Every tag, with its colour and what it applies to. |
| `create_tag` | Add a new tag to the list. |
| `rename_tag` | Rename a tag everywhere it is used. |
| `set_tag_color` | Change a tag's dot colour. |
| `set_tag_scope` | Set whether a tag applies to agents, tickets or both (narrowing removes it from the other kind). |
| `delete_tag` | Delete a tag and remove it from every agent and ticket that carries it. |
| `set_agent_tags` | Add and remove existing tags on one agent; its other tags stay. |

### System Reference

| Tool | What it does |
|---|---|
| `search_system_reference` | Search Soleon's own reviewed documentation of how the platform works. |
| `get_system_reference_topic` | Read one System Reference topic in full, with its parent and child topics and default values. |
| `find_link_targets` | Find the page or record in Soleon that a link should point to. |
| `build_link` | Build the Soleon web address for one page or record. |

### Governance

| Tool | What it does |
|---|---|
| `list_role_change_audit` | The platform's role-change audit trail (newest first, cursor-paginated). |

### Business Center — Tickets

| Tool | What it does |
|---|---|
| `list_tickets` | The tickets on the Tickets pipeline: title, tags, stage, submitter, the 3 agent-scored metrics, votes, comments — score-rank sorted, in pages. Ideas are not listed here. |
| `get_ticket` | One ticket in full: content, scores with provenance, stage, linked agent, votes, comments. |
| `create_ticket` | File a new ticket (title required). |
| `update_ticket` | Edit a ticket — content fields for its author or an admin; score overrides are admin-only. |
| `delete_ticket` | PERMANENTLY delete a ticket and every vote, comment and reaction under it. |
| `set_ticket_stage` | Move a ticket to a stage: Submitted idea, Discovery, Spec, Build, Test or Launch. |
| `launch_ticket_production` | Launch a ticket, which puts its linked agent live in production. *Production server only.* |
| `set_ticket_archived` | Archive or unarchive a ticket (hidden, nothing deleted). |
| `start_ticket_configuration` | Start the Configuration agent's run for a ticket at Build, or start it again after it failed. |
| `add_ticket_target` | Add an agent to the list of agents a ticket updates. |
| `remove_ticket_target` | Drop one agent from that list. |
| `link_ticket_agent` | Point a ticket at an existing agent, or replace the agent it names (admin only). |
| `detach_ticket_agent` | Clear a ticket's agent link (admin only); the response says what happened to the agent. |
| `list_ticket_comments` | A ticket's discussion comments (oldest first) with reply threading and vote counts. |
| `add_ticket_comment` | Add a comment or threaded reply. |
| `edit_ticket_comment` | Rewrite a comment you wrote. |
| `delete_ticket_comment` | Delete a comment you wrote (or any, for an admin). |
| `vote_on_ticket` | Upvote or downvote a ticket. |
| `retract_ticket_vote` | Remove your vote from a ticket. |
| `vote_on_ticket_comment` | Upvote or downvote a comment. |
| `retract_ticket_comment_vote` | Remove your vote from a comment. |
| `react_to_ticket` | Add or remove an emoji reaction on a ticket (the same call twice removes it). |
| `react_to_ticket_comment` | Add or remove an emoji reaction on a comment. |
| `react_to_ticket_score` | Add or remove an emoji reaction on one person's score entry. |
| `set_ticket_party_score` | Submit or revise your own scores for a ticket (business impact, difficulty, agent suitability). |
| `delete_ticket_party_score` | Withdraw your own score from a ticket. |
| `get_business_center_settings` | The Business Center settings: the tags a ticket may carry, the scoring rubric and related settings. |
| `update_business_center_settings` | Change Business Center settings (admin only). |

### Business Center — Specs and QA

| Tool | What it does |
|---|---|
| `get_ticket_spec` | A ticket's spec: the latest version's text and its version details. |
| `put_ticket_spec` | Write a new version of a ticket's spec (`format` is required: html or markdown). |
| `list_ticket_spec_versions` | Every version of a ticket's spec, newest first, with its approval state. |
| `get_ticket_spec_version` | Short-lived links to one version of a spec (not the text itself). |
| `rename_ticket_spec` | Rename the latest version of a spec. |
| `delete_ticket_spec_version` | Delete a draft version of a spec (versions under review or decided cannot be deleted). |
| `set_ticket_spec_approvers` | Ask named people to approve a spec version, or change who is asked. |
| `decide_ticket_spec_version` | Record your approval or rejection of a spec version (requested approvers only). |
| `list_ticket_qa` | Every QA request on a ticket, newest first, with the feedback its testers left. |
| `get_ticket_qa_session` | One tester's whole conversation with the agent under test, with their feedback. |
| `set_ticket_qa_summary` | Record a QA request's one feedback summary. |

### Business Center — Idea board

| Tool | What it does |
|---|---|
| `list_board_ideas` | The Idea board: every idea with its I-number, title, description, author, votes, comments and scores. |
| `get_board_idea` | One idea by its id or I-number. |
| `post_idea` | Post an idea (a title and a description) on the Idea board. |
| `move_board_idea` | Move one idea in the board's shared Default order. |
| `set_board_idea_archived` | Archive or unarchive an idea (hidden, nothing deleted). |
| `delete_board_idea` | PERMANENTLY delete an idea and everything under it. |
| `dismiss_idea_duplicate` | Remove one possible-duplicate flag from an idea. |
| `draft_idea_merge` | Draft one combined description for merging an idea into its possible duplicate. |
| `merge_duplicate_idea` | Merge an idea into the item it is flagged as a possible duplicate of. |
| `convert_idea_to_ticket` | Turn an idea into a new ticket linked to it (admins and builders only). |
| `link_idea_to_ticket` | Link an idea to a ticket that already exists (admins and builders only). |
| `unlink_idea_from_ticket` | Remove the link between an idea and a ticket. |

### Business Center — Discovery

| Tool | What it does |
|---|---|
| `list_discovery_requests` | Discovery requests: person, agent, modality, status, injected context. Filter by `subject_ref` or `person_ref`. |
| `get_discovery_request` | One request's full tree in one call: META, materials, interview summary location, form. The answer can carry an invite link: never save it. |
| `create_discovery_request` | Ask a person for knowledge a ticket needs — an AI interview (`conversation`) or a `form`. |
| `update_discovery_request` | Edit a request: status, injected context and questions, and related fields. |
| `delete_discovery_request` | Delete a request created in error (permanent). |
| `get_discovery_form` | Read a form request's questions. Read before `put_discovery_form`. |
| `put_discovery_form` | Write the questions on a form request (replaces the whole list). |
| `get_discovery_invite_link` | The link the person uses to answer a request (reused while still valid). |
| `revoke_discovery_invite_link` | Stop every link a request issued from working. |
| `send_discovery_invitation_email` | Send the person the invitation email for a request. |
| `set_discovery_brief_template` | Write the working brief of a request whose interview has not started. |
| `remove_discovery_brief_template` | Remove that working brief. |
| `get_discovery_brief` | Read the living brief the interviewer agent writes during an interview. |
| `get_discovery_conversation` | Read the record of an interview as a markdown transcript. |
| `get_discovery_transcript` | Read an interview's messages, oldest first, one page at a time. |
| `end_discovery_interview` | End a conversation interview now, as the app's "End interview" does. |
| `write_discovery_summary` | Ask for the summary of an ended interview (written in the background). |
| `get_discovery_summary` | Read the summary written when an interview finished. |
| `manage_discovery_coverage` | Check whether an interview covered what the owner wanted covered. |
| `manage_discovery_library` | Manage a ticket's reusable library of questions that new requests draw on. |
| `list_discovery_people` | The Directory of people, with Cognito candidate matching and email duplicate check. |
| `manage_discovery_person` | Create, update or delete a person in the Directory. |
| `list_discovery_materials` | Materials (links, notes, files, photos) for one request or a ticket's list — names and ids, no file contents. |
| `manage_discovery_material` | Add, remove, assign or unassign materials. |
| `get_discovery_material_text` | Read what is inside one material: its text and its pictures. |
| `get_material_download_link` | A short-lived (15-minute) download link for one stored material file. |

## Known gaps / wishlist

- Several surfaces deliberately stay UI-only for now: knowledge-base restore and watch
  deletion, and custom-MCP server deletion.
- A draft exists on the dev tier only: every draft-editing tool changes dev, and staging
  and production change only through promotion.

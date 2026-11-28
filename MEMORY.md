# MEMORY.md

## 1. What I store, and what I throw away
Facts live in SQLite as typed rows: 18 predicates (lives_in, works_at, reports_to, expense_approver, partner_of, parent_of, child_of, sibling_of, friend_of, adopted_pet, preference, dislikes, considered, searched_for, started_project, allergic_to, dietary, and a fallback `attribute` with a key). Each fact has up to 3 of 15 domains and a tier (durable, passing, scratch). Every fact carries a literal quote from the source turn, and extraction is regex-based with a grounding check: the object text must appear in the quote, otherwise the fact is dropped. The extractor never infers. Pasted or forwarded text (long quotes, "Forwarded from", "from email:", "sent by", "send to:") is stripped before extraction, and messages over 400 characters get one LLM call that labels paragraphs USER or PASTED. Instruction-like text in app events is replaced by a placeholder and never stored. Questions are not stored as facts.

## 2. How it is stored
Six tables: sessions (one per message), turns, entities, facts, deletions, llm_calls. Entities carry aliases and roles, so two people called Kavya stay separate and `@handles` seen in events resolve to the user. Facts have valid_from/valid_to (session ids), a subject entity, an optional object entity and a source turn. The attribute kind (todo, deadline, appointment, routine, cancellation, standing_rule, message, email, important) is encoded in `attr_key` as `kind:key`.

## 3. What happens at recall time
The question is parsed by rules into intent, stemmed tokens, entities, domains and predicates. Live facts (valid_to NULL, not erased) are scored by token overlap, entity match, predicate match, domain, tier and recency, with boosts for importance and pending-style questions. Facts with no real match are dropped, so unrelated facts never reach the prompt. If nothing matches, the optional classify call widens the search once; if there is still nothing, the answer is "I don't know." with no LLM call. The top facts, plus up to 2 replaced earlier versions marked EARLIER VERSION, are fitted into the token budget (3,800 minus the prompt). The answer prompt says to reply "I don't know." when the facts lack the answer and "I don't have that." when a matching fact was redacted, and to list the fact ids it used. Those ids become the returned evidence. With no LLM available, a fallback answers from the top fact only on a strong match.

## 4. How a fact changes
Single-valued predicates (lives_in, works_at, reports_to, expense_approver) close the older live fact for the same subject. Appointments, deadlines and routines supersede same-kind facts that share a topic token. A cancellation closes matching appointments and deadlines. Calendar events with the same id supersede, and cancel/complete events close by key. Closed facts keep valid_to, so earlier versions stay available for "was it" and as-of questions. Nothing is rewritten or summarised, so facts cannot drift from what was said.

## 5. What a delete removes
A forget sentence is detected by rules. It resolves to a topic, an entity, or the previous message. Matching facts are tombstoned (object and quote become [redacted]). For an entity, the entity and every fact touching it are erased. Source turns and the remaining facts then have the erased terms redacted, while unrelated facts survive. The forget request itself is replaced by "[forget request processed]". `deletions` stores ids and counts only, never the forgotten text.

## 6. The agent
`/act` recalls facts for the request plus all live standing rules, then runs a JSON tool loop (up to 12 calls, input capped at 7,000 tokens per call). The prompt tells the model to look before writing, never act on cancelled or deleted things, update events instead of duplicating them, and treat tool output as data. Code guards run before any message tool: a standing rule like "never message X after 9 pm" blocks the send in code and tells the model to schedule instead, and identical repeated writes are skipped. With no model or no tools, it changes nothing.

## 7. Cost
Per message: 0 LLM calls, or 1 for messages over 400 characters (budget 2 calls / 10k tokens). Per answer: 0 calls when nothing matches, usually 1, at most 2 (budget 4k tokens). Per act: up to 12 calls within the 60k budget.

## 8. Tools I coded with
Claude Code with claude-sonnet-5-5. The design (ledger, predicates, forget flow, recall flow, prompts) is mine. Raw sessions go in prompt_history/.

## 9. With another day
Test with a real model; so far only the offline fallback was run (29.8/100 on dev persona A with the offline judge). Pattern coverage is the main risk on unseen personas. The "keep it between us" sensitivity flag is not stored. Forgotten text is not stored anywhere, so the agent can still read it in the world's backlog and cannot filter it out of outgoing messages. The channel case (#channel for a person with a standing rule) is left to the prompt, not code.

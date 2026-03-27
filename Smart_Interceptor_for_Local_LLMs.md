# **Architectural Design and Implementation Plan for a Context-Aware Recursive Language Modeling Middleware**

## **Introduction**

The rapid proliferation of open-source artificial intelligence coding agents and terminal-based command-line interfaces (CLIs), such as OpenCode and Aider, has catalyzed a fundamental paradigm shift in software engineering.1 These tools function as sophisticated, autonomous frontends, capable of orchestrating complex, multi-file codebase modifications through natural language prompts. However, their underlying architecture is inherently bound to a flawed operational assumption: the conflation of computational memory with processing power via the mechanism of the context window. By operating under the assumption that the processor and the memory are the exact same entity, these tools execute a brute-force strategy, blindly transmitting an ever-expanding, monolithic array of historical messages, system prompts, and raw file contents to the underlying Large Language Model (LLM) through standardized OpenAI-compatible endpoints.1

While frontier cloud-based models equipped with million-token context windows can theoretically ingest and process these massive payloads, the reality for local, constrained inference engines—such as those running via llama.cpp with 4K to 8K context windows—is catastrophic.5 When an AI coding CLI injects thousands of lines of raw code into a standard JSON payload, the local LLM suffers from a phenomenon defined as "Contextual Rot".7 The model quickly saturates its operational token limits, leading to severe attention degradation, the hallucination of non-existent logic, and a complete collapse in reasoning performance.7 To a local LLM with an 8K window, an unoptimized payload from OpenCode is a computational death sentence.

This report details the exhaustive architectural design and comprehensive implementation plan for an agnostic, context-aware middleware system. Operating as a "Surgical Context Proxy," this system is designed to sit directly between standard AI coding CLIs and a constrained local LLM server. By leveraging the rand/loop orchestration framework and the high-performance rlm-core library, the proposed middleware fundamentally decouples persistent memory from the immediate processing context window.8 It intercepts the monolithic JSON payload, surgically deconstructs it into actionable ontological components, and manages the contextual state through Recursive Language Modeling (RLM) and Hypergraph Memory (HGMem) structures.10 The resulting architecture establishes a processing environment where the frontend CLI operates under the seamless illusion of infinite context, while the local LLM never processes more than a highly optimized, high-fidelity fraction of strictly necessary tokens.

## **The Agnostic Problem and the Mechanics of Contextual Rot**

The core systemic challenge addressed by this architecture is the "Agnostic Problem." Frontends like OpenCode and Aider are intentionally designed to be provider-agnostic, expecting a unified, standardized interface modeled explicitly after the OpenAI /v1/chat/completions specification.4 Because the frontend lacks any intrinsic awareness of the backend model's specific architectural constraints or token limitations, it defaults to a naive, push-based data transmission mechanism.

When OpenCode initiates a request to the proxy, it typically dispatches a JSON payload structured as follows:

| JSON Payload Structure |
| :---- |
| {"model": "local-llama", |
| "messages":} |

To the OpenCode CLI, this is standard protocol. To the Loop Middleware, this payload is not a single, indivisible blob of text, but rather a menu of structured data requiring differential treatment based on temporal relevance and operational necessity.

## **The Vectors of Contextual Rot**

In a long-running, multi-turn coding session, context accumulates rapidly through several compounding vectors. First, the conversational history expands with every turn, detailing user requests, intermediate assistant logic, and clarifications.7 Second, large file reads for codebase exploration result in massive strings of raw text being appended directly into the messages array.7 Third, the frontend often injects extensive tool outputs, such as terminal commands, bash execution logs, and linter errors, to provide the LLM with execution feedback.7 Finally, the model's own agentic reasoning traces and internal thought processes consume valuable token space.

As this unstructured data grows, the context window fills entirely with "Contextual Baggage." Constrained local models face a hard mathematical limit. The widely adopted Retrieval-Augmented Generation (RAG) approach attempts to mitigate this by segmenting documents into chunks, storing them in a vector database, and retrieving relevant segments based on semantic similarity.15 However, standard RAG assumes a passive model that can only wait for external orchestration.15 Standard push-based prompt stuffing guarantees failure when the payload exceeds the context limit, resulting in truncated API requests, dropped system prompts, or severely degraded attention distribution where the model succumbs to the "lost in the middle" phenomenon.

## **Theoretical Framework: Recursive Language Modeling (RLM)**

To overcome the inherent constraints of linear context windows, this architecture relies on the implementation of Recursive Language Models (RLM). Introduced as a disruptive paradigm shift in processing arbitrarily large contexts by researchers at MIT CSAIL, RLM operates on a simple yet revolutionary premise: it transforms the context from a static "input" into an external, manipulable "environment".15

Instead of attempting to force a massive, 100,000-token document into the model's limited token space, the RLM framework provisions a persistent, sandboxed Read-Eval-Print Loop (REPL).8 The overwhelming context is externalized as a programmatic variable within this Python environment. The root language model is then prompted to write executable code to explore, search, and dynamically slice the information.15

The model acts as an active agent equipped with "hands" and "eyes." For example, if a large file is loaded into the variable context\_file\_v1, the LLM can generate a localized Python script utilizing standard libraries to extract only the relevant class definitions or function signatures. Furthermore, RLM allows the model to recursively query smaller sub-models via a dedicated API (e.g., llm\_query()) to synthesize findings before returning a finalized answer to the user.8 This programmatic decomposition allows a highly constrained model to process effectively unbounded context lengths with zero token overflow, drastically outperforming standard long-context scaffolds and RAG pipelines.17

## **Theoretical Framework: Hypergraph Memory (HGMem)**

The second foundational pillar of the middleware architecture is Hypergraph Memory (HGMem), a dynamic, expressive persistence structure designed explicitly for complex relational modeling and global sense-making over extended contexts.11 Traditional memory systems deployed in AI agents generally rely on simple vector databases or linear SQLite tables that accumulate isolated, independent facts. This static, passive storage methodology overlooks the critical higher-order correlations between discrete pieces of information, inevitably leading to fragmented reasoning and a weak global understanding of the software project over long sessions.10

A hypergraph mathematically extends standard graph theory. It is defined as a structure where hyperedges correspond to distinct memory units, enabling the progressive formation of higher-order interactions.10 Unlike a standard graph where an edge connects exactly two nodes, a hyperedge in HGMem can encompass any arbitrary number of nodes, allowing for the flexible modeling of complex ![][image1]\-ary relationships (![][image2]).12

In the context of the rand/loop orchestration framework, this SQLite-backed memory store maintains an evolving map of decisions.9 The memory evolves through strictly defined lifecycles: task-level memory, session-level memory, and long-term memory.22 By representing conversational history, codebase architectural rules, and extracted logic as interconnected hyperedges rather than flat text logs, the middleware can dynamically rehydrate the context of a local LLM with highly relevant, situated knowledge structures that provide strong propositions for deeper reasoning.10

## **Conceptual Workflow Diagram: The Surgical Context Proxy**

The middleware operates as a multi-layered proxy interceptor. It listens on a designated local port (e.g., http://localhost:8888/v1), presenting itself to the frontend CLI as a standard OpenAI-compatible API.13 Under the hood, it routes the intercepted payloads through the rlm-core orchestration engine before communicating with the actual local LLM running on llama.cpp or vllm or any other provider.5

The architecture is systematically divided into five distinct operational layers, each handling a specific facet of the contextual deconstruction and execution pipeline.

| Layer Designation | Underlying Technology | Primary Architectural Role |
| :---- | :---- | :---- |
| **Ingress Layer** | FastAPI / Python | Mimics the OpenAI /v1/chat/completions endpoint. Manages connection streaming (SSE), payload validation, and request interception.13 |
| **Logic Orchestration** | rlm-core (Rust/Python) | Manages the Recursive Loops. Parses the intercepted payload, isolates the active intent, and orchestrates the splitting of large tasks into programmatic sub-queries.9 |
| **Memory Persistence** | SQLite (WAL mode) | Stores the Hypergraph Memory (HGMem). Maintains the tiered lifecycle of old decisions, architectural facts, and reasoning traces across sessions.9 |
| **Execution Sandbox** | Python REPL | Holds the "Old" data and massive file reads as manipulable variables. Executes LLM-generated exploration code, keeping the immediate LLM prompt strictly "New".8 |
| **Egress Synthesis** | llama.cpp / LiteLLM | Translates the compressed sub-queries to the local LLM, generates the actual text for the small sub-tasks, and streams the synthesized response back to the client.5 |

## **Payload Interception and Deconstruction: Recursive Pruning**

When an AI CLI like OpenCode dispatches a request, a naive proxy simply forwards this payload directly to the inference engine. The Surgical Context Proxy, however, applies a rigorous strategy defined as "Recursive Pruning." This methodology treats the incoming messages array as a structured stream, deconstructing it into three distinct ontological categories: the Head, the Tail, and the Body.

## **Identity Separation: Isolating the Head (The Active Intent)**

The "Head" constitutes the most recent user command. In any multi-turn development conversation, the final message in the JSON array represents the Active Intent (e.g., "Refactor the authentication middleware in these files to use JWT"). This is the only component of the payload that absolute requires "High Fidelity" preservation.7

Upon receiving the payload, the rlm-core orchestration layer detaches this final message. It then passes the Active Intent through Loop's proprietary Pattern Classifier to determine the operational complexity of the task.9 The classifier evaluates a fundamental routing question: does the execution of this specific command require the model to remember the nuanced conversation history, or does it merely require the model to look at the isolated code state?

If the Pattern Classifier determines that the task is "New" and inherently stateless, the proxy immediately clears the working context window. It archives previous interactions into the Hypergraph Memory for later retrieval and proceeds strictly with the Head. This localized separation drastically reduces token consumption and eliminates the cognitive overhead associated with processing irrelevant conversational history.

## **The History Fold: Compressing the Tail**

The "Tail" comprises everything preceding the final message—the contextual baggage of the ongoing chat session. Passing a raw, 4,000-token conversational history to an 8K-context local LLM leaves insufficient room for output generation and codebase context, effectively paralyzing the model.

If the Pattern Classifier determines that the Active Intent relies on prior conversational turns for context, the Loop middleware does not pass the history raw. Instead, it initiates a process known as the "History Fold." rlm-core triggers a Recursive Sub-Query, dispatching the Tail to a tiny, highly quantized auxiliary model (such as a local Mistral-7B or Llama-3-8B specifically tuned for summarization).9 This sub-query is executed with an explicit meta-prompt:

"Analyze the provided multi-turn conversation history. Summarize the architectural decisions, constraints, and progress made thus far into a highly dense list of 10 bullet points. Strictly omit conversational filler."

The resulting output—a condensed state of approximately 200 tokens—replaces the original 4,000-token Tail in the proxy's internal state.9 This semantic compression maintains the logical continuity of the session without heavily penalizing the context window of the primary execution model. The "History Fold" ensures that the local LLM is guided by the overarching trajectory of the session while remaining entirely unburdened by the raw token volume of previous interactions.

## **Data Offloading: The Body and the REPL Variable**

The "Body" represents the most critical threat to constrained local LLMs: raw data injections. Tools like Aider and OpenCode routinely append the entire contents of requested files directly into the system or user messages to provide context.1 An instruction to "Change the login logic in all files" might prompt the frontend to read fifty files and inject up to 100,000 tokens of raw code into the JSON payload.1

The middleware actively scans the incoming payload for these massive data blocks. Using Abstract Syntax Tree (AST) heuristics, line-length analysis, and character density metrics, the proxy detects when a frontend is injecting file contents. Instead of putting these 2,000-line files into the immediate prompt, the Loop middleware violently intercepts the read result.

The intercepted text is stripped entirely from the payload and written into the persistence layer of the sandboxed Python REPL environment as an active variable.8 For example, the proxy executes the background operation within the sandbox: context\_file\_v1 \= "...", incorporating the massive codebase string directly into isolated system memory. This is the mechanism by which RLM transforms the context from an input stream into an external environment.15

## **Recursive Query Translation and Orchestration**

With the Head isolated, the Tail compressed, and the massive Body offloaded to the REPL, the proxy must now translate the frontend's original intent into a "Scripted Query" that the local LLM can execute.

Standard Model Context Protocol (MCP) implementations operate on a pull-based mechanism. In MCP, the model must possess the cognitive capacity and internal reasoning to autonomously recognize the need to ask for a tool.3 This consistently fails in highly constrained, local models that lack the parameter count to reliably manage complex tool orchestration alongside coding tasks. The Loop-as-Middleware architecture utilizes a push-filtered paradigm. The middleware proactively shapes and manages the environment for the model, ensuring the LLM only observes the curated "Gold" rather than forcing it to sift through the "Ore."

When the Body is offloaded to the REPL, rlm-core generates a highly structured Synthetic Prompt wrapped around the Active Intent (the Head) and the Compressed History (the Tail):

"You are an expert developer. The actual files being discussed are too large to fit in your context window and have been loaded into the Python REPL variable context\_file\_v1.

Historical Context:

User Request:

\[Inserted Active Intent\]

To answer the user, write a Python script using the REPL to search, extract, and analyze context\_file\_v1. Output your script inside \`\`\`repl blocks."

The local LLM, receiving this highly optimized 500-token prompt, generates a targeted Python script. For a 50-file project, the LLM writes a script to find the "Login" string in all 50 files, extract only the three relevant lines surrounding the match from each file, and output the result. The rlm-core sandbox executes this code asynchronously, captures the localized 150-line output, and feeds it back to the LLM.8 The LLM feels as though it has a 100K context window because the irrelevant "Trash" was aggressively filtered out by the middleware before it ever reached the model's eyes.17

| Feature Comparison | Standard MCP Integration | Loop-as-Middleware (RLM) |
| :---- | :---- | :---- |
| **Operational Paradigm** | Pull-based (Model must ask) | Push-filtered (Middleware manages) |
| **Context Handling** | Raw injection of tool outputs | Surgical summarization and pruning |
| **Data Environment** | Token Space (Context Window) | Externalized Python REPL Sandbox |
| **Suitability** | Frontier Cloud Models (\>100K context) | Constrained Local Models (\<8K context) |
| **Cognitive Load** | High (Requires tool orchestration logic) | Low (Focuses solely on Python script generation) |

## **Stateful Persistence via Hypergraph Memory**

To support long-running development sessions that span multiple days or weeks, the middleware utilizes the SQLite-backed Hypergraph Memory (HGMem) to maintain continuity.9 The stateful persistence mechanism guarantees that the local LLM retains deep contextual awareness of the codebase without relying on the frontend to supply massive, redundant payloads.

As the local model executes sub-queries and finalizes responses, rlm-core actively captures "Reasoning Traces." These traces represent the logical decision trees linked to specific coding outcomes.9 The Memory Evolution module transitions this captured data through its defined lifecycle.22 Task-tier memory holds the immediate variables in the REPL and short-term conversational summaries. Session-tier memory forms hyperedges connecting the files modified during a single coding sprint. Long-term memory persists foundational architectural facts within the SQLite database (e.g., "This project strictly mandates generic type hints over the use of Any").22

If a developer closes OpenCode and reopens it the next day, the frontend CLI initiates a new session, effectively wiping the client-side history. A standard architecture would require the user to manually re-explain the project rules. The Surgical Context Proxy detects the project initialization and proactively queries the HGMem. It rehydrates the proxy's local state by injecting the high-confidence Long-Term Tier hypergraph summaries directly into the initial system prompt. The model is instantly situated within the integrated knowledge structure, providing strong propositions for deeper reasoning without re-sending the entire history.10

## **Handling Contextual Rot in Egress Generation**

Contextual Rot is not exclusively an ingress phenomenon; it also occurs during generation when the local LLM attempts to produce an excessively long response. If a constrained model attempts to write a 3,000-line file refactor in a single, continuous output stream, the self-attention mechanism degrades. The model will inevitably succumb to hallucination, looping syntax, or logical collapse before completion.

The Loop middleware manages Egress Contextual Rot by strategically intercepting the model's output stream before it reaches the frontend. If rlm-core detects that the generated code block is approaching a mathematically safe threshold (e.g., 1,500 tokens), it forces a recursive wrap. The proxy signals the LLM to halt generation gracefully. It then executes a hidden sub-query to commit the successfully generated chunk directly to the REPL environment, clearing the context window. The middleware subsequently prompts the LLM to continue writing the next logical block based on the newly committed state.

To the OpenCode frontend, this highly complex interruption and resumption process is entirely invisible. The FastAPI egress layer buffers these recursive chunks and continuously streams the concatenated result to the user via Server-Sent Events (SSE). This establishes the illusion of a single, flawless, uninterrupted generation sequence, effectively bypassing the output constraints of the local model.13

## **Comprehensive Implementation Plan**

The realization of the Surgical Context Proxy requires a highly structured, multi-phase engineering approach. The system combines high-concurrency Python networking with safe, isolated environment execution, utilizing FastAPI, rlm-core, and SQLite.

## **Phase 1: Infrastructure and Ingress Layer (FastAPI)**

The initial phase establishes the transparent proxy skeleton. Utilizing FastAPI and the ASGI server uvicorn, the proxy must expose routes that flawlessly mimic the OpenAI specification, ensuring seamless integration with tools configured to use custom base URLs.13

1. **Route Implementation:** Construct the POST /v1/chat/completions and GET /v1/models endpoints to capture incoming traffic from OpenCode.13  
2. **Schema Validation:** Utilize rigorous Pydantic models to strictly enforce the OpenAI request payload schema. This includes capturing the model identifier, the messages array, the stream boolean flag, and parameters like temperature.24  
3. **Concurrency Configuration:** Ensure the FastAPI application handles asynchronous requests natively. Utilizing asyncio is critical to prevent thread blocking during intensive REPL operations or SQLite writes.25  
4. **Proxy Pass-Through Verification:** Implement a naive, transparent pass-through mechanism to verify end-to-end network connectivity between the frontend, the proxy, and the backend llama.cpp server prior to introducing complex deconstruction logic.

## **Phase 2: Interception and Deconstruction Logic**

This phase integrates the core rand/loop parsing logic to separate the incoming payload into the Head, Tail, and Body ontologies.9

1. **Active Intent Isolation:** Implement a localized JSON parser that slices messages\[-1\]. Pass this string to the lightweight rlm-core intent classifier to flag operational complexity and statefulness.  
2. **Body Detection Heuristics:** Develop regular expression and structural analysis routines to scan earlier messages for massive code blocks. Implement a threshold metric: any user or system message containing more than 50 lines of contiguous code or exceeding 1,000 tokens is flagged as Body data.  
3. **Tail Compression Algorithm:** Configure a secondary LiteLLM client pointing to an ultra-fast local summarizer model. Route all non-Body historical messages to this endpoint with the meta-summarization prompt. Replace the raw history in the internal state dictionary with the compressed 200-token output.

## **Phase 3: Sandboxed Execution Environment (REPL)**

The third phase implements the externalized computational environment, representing the most critical element of the Recursive Language Modeling paradigm.8

1. **REPL Instantiation:** Integrate rlm-core to spin up an isolated, persistent Python REPL environment distinctly mapped to the current active OpenCode session.9  
2. **Variable Injection:** Create automated data injection scripts. When Body data is detected in Phase 2, the proxy must execute an asynchronous command within the REPL sandbox: exec("context\_file\_N \= ''''''").  
3. **Synthetic Prompt Generation:** Construct the dynamic system prompts that instruct the local LLM to write Python search and extraction scripts instead of answering the user directly.  
4. **Execution and Feedback Loop:** Build the asynchronous execution loop that captures LLM-generated \`\`\`repl code blocks, executes them securely within the sandbox, and appends the standard output (and standard error) back to the LLM's working context for the next recursive iteration.8

## **Phase 4: Memory Evolution and Persistence**

Phase 4 bridges the session data to the SQLite disk to establish continuity and epistemic verification across terminal restarts.22

1. **Database Schema Design:** Architect the SQLite implementation of the Hypergraph Memory. Create a Nodes table (ID, Content, Type) and an Edges table supporting JSON arrays to map ![][image1]\-ary relationships between facts and codebase files.9 Configure the database in Write-Ahead Logging (WAL) mode to support concurrent read/write operations during execution.  
2. **Trajectory Capturing:** Configure rlm-core trajectory events to log decision trees, successful tool outputs, and user constraints directly to the SQLite database.9  
3. **Rehydration Logic:** Implement a startup check. When a new connection originates from a recognized project path, query the Hypergraph for High-Confidence Long-Term Nodes and systematically append them to the initial system prompt, bypassing the need for frontend repetition.

## **Phase 5: Egress and Streaming Synthesis**

The final implementation phase addresses the complexities of communicating the asynchronously processed results back to the synchronous or streaming frontend.23

1. **SSE Streaming Implementation:** Implement Server-Sent Events in FastAPI. As llama.cpp yields tokens for the final synthesized answer, the proxy must catch and yield these tokens in the exact chunk format expected by the OpenAI specification: data: {"id": "...", "choices": \[{"delta": {"content": "..."}}\]} \\n\\n.13  
2. **Visibility Toggles:** During the hidden RLM recursive loops (e.g., when the LLM is writing and executing Python scripts), the frontend sits idle. Implement a "thought streaming" toggle that streams sanitized updates (e.g., \> Proxy: Analyzing 50 files via REPL...) to the frontend to prevent connection timeouts and significantly improve user experience.  
3. **Egress Rot Prevention:** Monitor the generated token count continuously. If the mathematically defined threshold is breached, gracefully pause the stream, commit the output to the REPL, prompt the LLM to continue, and seamlessly resume generation without breaking the SSE connection.

## **Verification Means and Testing Protocols**

A middleware system responsible for intercepting and dynamically rewriting code generation workflows requires rigorous, exhaustive verification mechanisms. Testing must validate both the functional equivalence of the proxy (ensuring it behaves exactly like an OpenAI endpoint) and its performance optimization regarding absolute token reduction.

## **Unit Testing Framework**

Unit tests must target the isolated functions of the Deconstruction Logic and the REPL bridge without requiring an active LLM, ensuring deterministic validation.

| Test Category | Target Component | Verification Mechanism |
| :---- | :---- | :---- |
| **Payload Parsing** | JSON Interceptor | Feed simulated OpenCode payloads. Assert that Head is correctly identified as messages\[-1\]. |
| **Body Detection** | AST Heuristics | Feed payloads containing mixed natural language and 5,000-line Python scripts. Assert that the Body flag is triggered only on the scripts and successfully stripped from the payload. |
| **REPL Injection** | rlm-core Sandbox | Programmatically inject a string into a variable. Query the sandbox locally. Assert stdout strictly matches the injected string. |
| **Schema Validation** | FastAPI Routes | Assert that the proxy successfully returns standard HTTP 400 Bad Request errors for malformed OpenAI payloads, mimicking the official API behavior. |

## **Integration Testing**

Integration tests must evaluate the recursive loop execution from ingress to egress using a deterministic mock LLM to ensure orchestration stability.

**Test Case: Massive File Read (TC-MFR-01)**

* **Setup:** An OpenCode payload requests an explanation of a 30-file, 100,000-token project. The payload is sent to the proxy endpoint.  
* **Execution:** The proxy intercepts the payload. The mock LLM is programmed to respond with a pre-written Python script that searches the context\_file variables for the word "Configuration".  
* **Verification Means:**  
  1. Assert that the proxy does *not* forward the 100,000 tokens to the mock LLM endpoint.  
  2. Assert that the mock LLM receives the correctly formatted Synthetic Prompt.  
  3. Assert the REPL successfully executes the mock LLM's Python script without OS-level timeout errors.  
  4. Assert the final synthesized answer is correctly formatted and streamed back to the client via SSE.

**Test Case: History Compression (TC-HC-02)**

* **Setup:** A payload contains 50 messages of conversational history totaling 6,000 tokens.  
* **Execution:** The proxy routes the Tail to the summarizer model.  
* **Verification Means:** Assert the Compression Ratio. The original 6,000-token array must be reduced to an internal representation of less than 300 tokens while retaining the core semantic entities defined in the initial prompts.

## **System and Performance Benchmarks**

To definitively quantify the success of the Surgical Context Proxy, end-to-end performance benchmarks must be executed against baseline measurements (a direct connection to llama.cpp without the proxy intervention).

1. **Token Efficiency Ratio:** Calculate ![][image3] where ![][image4] is the number of tokens sent by the frontend and ![][image5] is the number of tokens actually processed by the core execution model. The target metric is a minimum 10x reduction on large file reads, demonstrating the efficacy of Data Offloading.  
2. **Latency Overhead:** Measure the round-trip time introduced by the FastAPI proxy and rlm-core REPL initiation. The architectural overhead must remain under 150 milliseconds per request, exclusive of LLM inference time, ensuring real-time responsiveness.  
3. **Rehydration Accuracy:** Simulate a session restart. Measure the semantic similarity between the original session's architectural constraints and the rehydrated hypergraph prompts injected by the memory layer.

## **Handling Edge Cases and Contextual Anomalies**

Deploying an agnostic middleware introduces highly specific edge cases that must be mitigated by design to prevent systemic failure.

## **Asynchronous Tool Calls and Callbacks**

Standard Model Context Protocol (MCP) implementations utilize native tool calling arrays within the JSON payload. If an AI frontend attempts to execute its own tools (e.g., Aider attempting to run a bash script directly), the proxy must not interfere with standard OpenAI tool\_calls arrays. The JSON parser must explicitly ignore messages with the role tool to prevent destructive recursive looping between the frontend's autonomous tools and the proxy's internal REPL sandbox.

## **REPL Infinite Loops**

When prompting an LLM to write exploratory Python code, there is an inherent risk of the model hallucinating an infinite loop (e.g., while True: without a break condition). The rlm-core sandboxed execution environment must enforce strict timeout parameters at the operating system level. If a REPL execution exceeds 5 seconds, the thread must be forcefully terminated, and the LLM must be prompted with an ExecutionTimeoutError, forcing it to rewrite its exploration script securely.

## **Contextual Hallucinations in the Tail Compression**

Small summarization models are occasionally prone to hallucination or data omission. If the History Fold accidentally removes a critical, non-negotiable user constraint (e.g., "Do not use Python 2 syntax"), the subsequent generation will fail. To mitigate this risk, the Hypergraph Memory utilizes Epistemic Verification. High-priority constraints explicitly requested by the user are flagged by the Pattern Classifier and stored in a separate Constraints table within the SQLite database. This specialized table entirely bypasses the summarization compression layer, guaranteeing the inclusion of these constraints in the final system prompt.9

## **Synthesis and Future Outlook**

The inherent computational limitations of constrained, local Large Language Models present a formidable barrier to the widespread, offline adoption of AI coding agents. Attempting to solve this fundamental limitation by infinitely scaling context windows merely defers the architectural problem, ultimately resulting in catastrophic latency, massive VRAM requirements, and severely degraded reasoning through attention dilution.

The architecture proposed herein fundamentally subverts this linear paradigm. By positioning a Surgical Context Proxy between the agnostic frontend and the constrained backend, the system ceases to treat context as a monolithic payload. Instead, it transforms context into a structured, highly manipulable environment. The strategic isolation of the Active Intent, the recursive summarization of the historical tail, and the externalization of massive file bodies into a sandboxed Python REPL completely eliminate the threat of Contextual Rot at the source.

Supported by the persistent capabilities of Hypergraph Memory to map complex, multi-turn decision trees, and facilitated by a high-concurrency FastAPI ingress layer, this middleware transforms a standard 8K-context local model into an inference engine capable of navigating 100K-token codebases with absolute precision. Furthermore, as the landscape shifts toward natively recursive models explicitly trained to interact with REPL environments, this proxy architecture acts as the crucial bridging infrastructure. Through disciplined payload deconstruction and programmatic execution, this comprehensive implementation provides a robust, highly efficient solution to the Agnostic Problem, redefining the operational boundaries of modern AI software development.

#### **Works cited**

1. Usage | aider, accessed March 27, 2026, [https://aider.chat/docs/usage.html](https://aider.chat/docs/usage.html)  
2. opencode-ai/opencode: A powerful AI coding agent. Built for the terminal. \- GitHub, accessed March 27, 2026, [https://github.com/opencode-ai/opencode](https://github.com/opencode-ai/opencode)  
3. Intro | AI coding agent built for the terminal \- OpenCode, accessed March 27, 2026, [https://opencode.ai/docs/](https://opencode.ai/docs/)  
4. How Coding Agents Actually Work: Inside OpenCode | Moncef Abboud, accessed March 27, 2026, [https://cefboud.com/posts/coding-agents-internals-opencode-deepdive/](https://cefboud.com/posts/coding-agents-internals-opencode-deepdive/)  
5. OpenAI Compatible Web Server \- llama-cpp-python, accessed March 27, 2026, [https://llama-cpp-python.readthedocs.io/en/latest/server/](https://llama-cpp-python.readthedocs.io/en/latest/server/)  
6. Running OpenAI's server Locally with Llama.cpp | by Tom Odhiambo | Medium, accessed March 27, 2026, [https://medium.com/@odhitom09/running-openais-server-locally-with-llama-cpp-5f29e0d955b7](https://medium.com/@odhitom09/running-openais-server-locally-with-llama-cpp-5f29e0d955b7)  
7. rlm-claude-code-spec.md \- GitHub, accessed March 27, 2026, [https://github.com/rand/rlm-claude-code/blob/main/rlm-claude-code-spec.md](https://github.com/rand/rlm-claude-code/blob/main/rlm-claude-code-spec.md)  
8. rlm-core \- PyPI, accessed March 27, 2026, [https://pypi.org/project/rlm-core/](https://pypi.org/project/rlm-core/)  
9. rand/loop: Unified RLM orchestration monorepo \- GitHub, accessed March 27, 2026, [https://github.com/rand/loop](https://github.com/rand/loop)  
10. Daily Paper Cast \- Transistor, accessed March 27, 2026, [https://feeds.transistor.fm/daily-paper-cast-ai](https://feeds.transistor.fm/daily-paper-cast-ai)  
11. Paper page \- Improving Multi-step RAG with Hypergraph-based Memory for Long-Context Complex Relational Modeling \- Hugging Face, accessed March 27, 2026, [https://huggingface.co/papers/2512.23959](https://huggingface.co/papers/2512.23959)  
12. Improving Multi-step RAG with Hypergraph-based Memory for Long-Context Complex Relational Modeling \- arXiv, accessed March 27, 2026, [https://arxiv.org/html/2512.23959v2](https://arxiv.org/html/2512.23959v2)  
13. AlirezaAzadbakht/minimal-fastapi-openai-proxy \- GitHub, accessed March 27, 2026, [https://github.com/AlirezaAzadbakht/minimal-fastapi-openai-proxy](https://github.com/AlirezaAzadbakht/minimal-fastapi-openai-proxy)  
14. Custom OpenAI-compatible provider options not being passed to API calls \#5674 \- GitHub, accessed March 27, 2026, [https://github.com/anomalyco/opencode/issues/5674](https://github.com/anomalyco/opencode/issues/5674)  
15. RLM: The Ultimate Evolution of AI? Recursive Language Models \- DEV Community, accessed March 27, 2026, [https://dev.to/gaodalie\_ai/rlm-the-ultimate-evolution-of-ai-recursive-language-models-3h8o](https://dev.to/gaodalie_ai/rlm-the-ultimate-evolution-of-ai-recursive-language-models-3h8o)  
16. hampton-io/RLM: A Node.js/TypeScript implementation of Recursive Language Models based on the research paper arXiv:2512.24601 by Zhang, Kraska, and Khattab. · GitHub \- GitHub, accessed March 27, 2026, [https://github.com/hampton-io/RLM](https://github.com/hampton-io/RLM)  
17. Recursive Language Models \- RLM \- arXiv, accessed March 27, 2026, [https://arxiv.org/html/2512.24601v1](https://arxiv.org/html/2512.24601v1)  
18. Recursive Language Models \- arXiv, accessed March 27, 2026, [https://arxiv.org/html/2512.24601v2](https://arxiv.org/html/2512.24601v2)  
19. SuperagenticAI/rlm-code: The Research Playground for the RLMSs and Coding Agents \- GitHub, accessed March 27, 2026, [https://github.com/SuperagenticAI/rlm-code](https://github.com/SuperagenticAI/rlm-code)  
20. \[2512.23959\] Improving Multi-step RAG with Hypergraph-based Memory for Long-Context Complex Relational Modeling \- arXiv, accessed March 27, 2026, [https://arxiv.org/abs/2512.23959](https://arxiv.org/abs/2512.23959)  
21. Improving Multi-step RAG with Hypergraph-based Memory for Long-Context Complex Relational Modeling \- ResearchGate, accessed March 27, 2026, [https://www.researchgate.net/publication/399276462\_Improving\_Multi-step\_RAG\_with\_Hypergraph-based\_Memory\_for\_Long-Context\_Complex\_Relational\_Modeling](https://www.researchgate.net/publication/399276462_Improving_Multi-step_RAG_with_Hypergraph-based_Memory_for_Long-Context_Complex_Relational_Modeling)  
22. rlm-claude-code/CLAUDE.md at main \- GitHub, accessed March 27, 2026, [https://github.com/rand/rlm-claude-code/blob/main/CLAUDE.md](https://github.com/rand/rlm-claude-code/blob/main/CLAUDE.md)  
23. fangwentong/openai-proxy: Transparent proxy for OpenAI API \- GitHub, accessed March 27, 2026, [https://github.com/fangwentong/openai-proxy](https://github.com/fangwentong/openai-proxy)  
24. Teachings/FastAgentAPI: Proxy for OpenAI \- GitHub, accessed March 27, 2026, [https://github.com/Teachings/FastAgentAPI](https://github.com/Teachings/FastAgentAPI)  
25. Real-time OpenAI response streaming with FastAPI \- Sevalla, accessed March 27, 2026, [https://sevalla.com/blog/real-time-openai-streaming-fastapi/](https://sevalla.com/blog/real-time-openai-streaming-fastapi/)  
26. README.md \- rand/rlm-claude-code \- GitHub, accessed March 27, 2026, [https://github.com/rand/rlm-claude-code/blob/main/README.md](https://github.com/rand/rlm-claude-code/blob/main/README.md)  
27. OpenAI-Compatible Endpoints \- LiteLLM Docs, accessed March 27, 2026, [https://docs.litellm.ai/docs/providers/openai\_compatible](https://docs.litellm.ai/docs/providers/openai_compatible)  
28. Scripting aider, accessed March 27, 2026, [https://aider.chat/docs/scripting.html](https://aider.chat/docs/scripting.html)

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAwAAAAXCAYAAAA/ZK6/AAAAmElEQVR4XmNgGAVDGuQB8XUgXg3EAkBcDsQrgfgUEE8HYn6EUgYGDSCeAMQqQPwfiK8AsRVUThIqlgHlg0ETEJsBcTBUMhpJThQqhqIBBs4B8UY0se1AfBhNDAzEGSAmZSOJKUDF0oCYGYiXIMkxREIlQf6AgXComCwQJzFANMJBCRBvQhYAAl4GSKjtBOJCIGZClR4FVAQABFYaQhfbMRoAAAAASUVORK5CYII=>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAC8AAAAYCAYAAABqWKS5AAAB40lEQVR4Xu2WSyhEURjHP+QReZZXEUoSZSFZWBAba1lIFmQhESJlRR6lZOG1YIM8IlEeG0kpWRFKKUvFQtnJihL/z3dnnHvI3LkzI033V7+a+X93ce453znnEjk4BB2RcA4+wnu4CjNMT/xj1uEMTIU18Anewjj1IX/QBLtgrJbbpRIewxAla4PvcFzJ/EY5XIJDMFmreUsffIXdSsYtw4Pn2Q8YRXABzsI8rWaVHpKBLipZopHxHgg4OXAKrsASreaJcNhI5v6uIBn8kZJRJ7yBmzCBZMk24BnJ7MV/PWoLbqERuAWrtJo38MnDg692BflwEuYahWtYZtTSjazV+O8rafAKbusFC/A432C/Gg7DUlhLMtAGpcYz5o/BJ8EB+EBy/BWYyx6JJnlptf9NcG8+k/SaC+45Hjyvih1S4CjJ6TAGM81lS/BRuQbnYZhWc3MJd7VsH55omRV4k3GPn8JmGGUue8Ug3IGhSjah/P68wXiG25Us28haSN6Yr2ZPZMFpko3p3lQ+wK3Mh0aMkkWQXF5u6ul7e9QZGS81zx6/xG/w7boMi/WCTQpJPgcu4CE8h3fwheToddML99SA5Jrno/OA5JZTl+0v4E8Anryf5BvcISjoIOlNK5pOCwcHB2t8ANqhYgilm1xfAAAAAElFTkSuQmCC>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEIAAAAYCAYAAABOQSt5AAADQklEQVR4Xu2XWaiNURiGX/M8ZrhATqYMISVRhkPkwnSBc+FGIiQpyZgpM8kYkRuSJBcSUZQhQzJEpkxJ5EIpUxES7+tb216+s3fn+PfGqbOfeutf7/r/vb5/rfWv79tAgQIVja1UPW9WNmpT57xZGSmhFnrzfzKO+k59ox5Qp6kPwftKXaHOh355A+yxnDlCtY7arahPsDFeUGeo56Et3YXF9j60F9lj+eM4tYRqFHmnYIN1jLwe1EeqWeQlpQl11nnzqcNUUeQthsUxOfL07C1qbOTlTEPqpPP07eqFHztf3PFGQvRis5x3gqrvPO0ATUSR8w9Q3ZyXE5OoCc4bBht8h/PrwALLB/qdFlG7HbUragtlk8/IPPn6bKp7Mxe09Ws5bzVsInR2xNSkujgvCToX/C5sTrV03nBYHEqxnp7e+BtcggXQ2HfkibmwnVgW62Bx5PUsKC8NYJniqu+ImE1t9uYfcBk2TllchGWq+BDPB0OoTt70jIKtwlrfEdGb6uPNctIBlhnKQi//BTYZ+eY2ylEC6HvURAz1HXliKTXemxlI1TYrfEeO6CxSjVTDd3huwooapVCPtvNK2ImdqiVUGR6DffOqRZRpdoe+TNxA5t/2pBZE2zgTVWEF1UFqW5DQAup6QWgrGx0N10oC2g0vYVmrc/BLUQQbPFuKnA57iWewATQZU6ntsO2u4DTjb8L9nl7UPm9m4RGyL4jQS+2P2tepYmoKNQ3p1D8Tv9+3BrZgpVDgenFJM6WJkJ4Gr0361p/XA2GDChU/qi10sPYPnlJetoNWQYzwZoQmSWOqlE7F8RpWgY6M7tPO1PkRF1SKaSIs06l0Hx38vdSMcC30d6E4aidGqz8H6QlqSr1FurhRNtGMZ0q916hq3kyAJlsLlUIlt2JQHaKFeQerecQT2E5UPCrQ1Kddpt2cOBY9+Ao24JbgjYH9V0nxEFakbYo80Zfa6byktKfuR+1lsE9CKC3eC9ddYS+uiVI5r117IfTp0E5cmVaBraomoXvw9Kdo3q87bCB9k/0iT2ykBjsvF3RGKA5N7vLIV4xamFXUBuoQtQdWzteFfXr6hAalHvjXqFpVkJWattR6bxYoUHH5AWIYog/6h26mAAAAAElFTkSuQmCC>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABkAAAAYCAYAAAAPtVbGAAABY0lEQVR4Xu2UPSiFURjH/z7yUb4SmZSUwcAkpTCR6WYx2SyySinFJNl8JIPZaKQUpSSlSxkspGQxmCjFIPF/PI/7np6oe647KPdXv7rv/5x7nnvOfc4LFPjXjNB3+kYv6T59suyVntBDG5esT78Wxw6do7VBtgddsC3IOukzbQiyrKihuy6rgC527XLhwgfZMEZHXTYI3cW6yyuhRxmNHEe5yxagReS/Cimj7S7LmWNokTo/kC+qoR2V9gMBk3TZhzGkoLtY9AMBXbTbhzGsQosM+IF8ck5foG3skaOcpwdI7soM3YZ2qdw16cgNG/uWFugufmrTCWjxW9oKLTRO1+gWLaaN9MHmZ5BQFhXvoEXEG8uak6mfn/vpmT1XQe+ONEmvZUP2/CvkV08hKV5PH2mpPUvXybHl3P4l9J420RXLhqHvvi+uoBd8KciiKKKn0AIdls3S6cwM4Ihu0p4gK/DH+AC5C0IGtyRslwAAAABJRU5ErkJggg==>

[image5]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAB8AAAAYCAYAAAACqyaBAAABo0lEQVR4Xu2UzSuFQRTGT/le+MhHWNDdWCgp2dgoiSKUQslGRPkXJHUtsKXISllIsbBAEVKSEgsLFkpZkOxYKBYSz+OcutN0qdv7ysJ96tedec7czsw7c45IUkn9gbrBB3gHV2APPJv3Bk7AocXp1evfwtEWGAe5jrcrmqjC8arBCyh0vEDKAduelyma5NrzqQvfCKIB0Od5zaKnnvf8LNErCU38rBmeNymanG/BVTqo9LzQdSyaPM8P/LayRV/4qR8IQbziNN901SF66mk/EFAlouX7Y/JZ0eRNfiCgusCOb/o6B6+i5RZP7AWLYA6sgH7z+UnXJLbpHhC18Sa4A5c2jquI6Km/K6dUcACGbZ4PnkQ7Xh1YBr0WW3XWUUegwZl/qUg0GbkXTU5uzCuLLZU20RNwExSTc20NSAEPoMBit6DKxqwa3rdf0gmJ9b/kzNvBmY0bwb6NI+BRdJPsoC0S+5rF9puwBsGCM2dbZr+nhpzYCNgAraAWjIIp0ZOP2ZqExQ7HBxMVfWydTqxU9F4ZmwDrYMZivBZuhpsvNy+pf6hPRelQSVz1AL4AAAAASUVORK5CYII=>

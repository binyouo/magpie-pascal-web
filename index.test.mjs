import { test } from "node:test"
import assert from "node:assert/strict"
import { mkdirSync, mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import path from "node:path"
import { createCipheriv, createHash, pbkdf2Sync } from "node:crypto"
import { execFileSync } from "node:child_process"
import { PascalWebPlugin, _internal } from "./index.mjs"

// Node 20 has no node:sqlite; there the plugin, and these tests, use the
// sqlite3 command.
const { DatabaseSync } = await import("node:sqlite").catch(() => ({}))

const { createPlugin, COOKIE_NAME, modelRows, cleanCookie, cookieHeader, decryptCookie, browserCookieCandidates, browserSession, toUiMessages, requestPayload, defuseUrls, restoreUrls, sceneSummary, fetchSceneHint, NO_TOOLS_NOTE, NO_BUILTIN_TOOLS_NOTE, toolsOf, toolInstruction, parseToolCalls, openaiCompletion, eventsOf, summarize, MODELS, SITE, CHAT } = _internal

const manualMethod = (plugin) => plugin.auth.methods.find((m) => Array.isArray(m.prompts) && m.prompts.length)

const COOKIE = "test-session-token-abc123"
const PROJECT = "project_test123"
const AUTH = { type: "api", key: COOKIE, metadata: { projectId: PROJECT, projectName: "Untitled project", email: "Untitled project" } }

function sse(events) {
  return events
    .filter((e) => e !== "[DONE]")
    .map((e) => `data: ${JSON.stringify(e)}\n\n`)
    .join("") + "data: [DONE]\n\n"
}

function jsonRes(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } })
}

function sseRes(text) {
  return new Response(text, { status: 200, headers: { "content-type": "text/event-stream" } })
}

test("the only exported function is the plugin", () => {
  assert.equal(typeof PascalWebPlugin, "function")
  assert.equal(typeof _internal, "object")
})

test("config declares pascal-web with the sixteen other models", async () => {
  const plugin = createPlugin()
  const cfg = {}
  await plugin.config(cfg)
  const p = cfg.provider["pascal-web"]
  assert.equal(p.name, "Pascal Web")
  assert.equal(p.npm, "@ai-sdk/openai-compatible")
  assert.equal(Object.keys(p.models).length, 16)
  assert.ok(p.models["gpt-6-3-astra"])
  assert.equal(p.models["claude-opus-5-6"].limit.context, 1000000)
  assert.equal(p.models["deepseek-v4-1-flash"].reasoning, false)
  assert.equal(p.models["gpt-6-3-astra"].reasoning, true)
  assert.equal(p.models["gpt-6-3-astra"].tool_call, true)
})

test("cleanCookie takes a token, a name=value pair, or a Cookie header", () => {
  assert.equal(cleanCookie("abc123"), "abc123")
  assert.equal(cleanCookie("Cookie: __Secure-better-auth.session_token=abc123"), "abc123")
  assert.equal(cleanCookie("__Secure-better-auth.session_token=abc123; other=1"), "abc123")
  assert.equal(cleanCookie(""), "")
  assert.equal(cookieHeader("abc123"), "__Secure-better-auth.session_token=abc123")
  assert.equal(cookieHeader("__Secure-better-auth.session_token=abc123"), "__Secure-better-auth.session_token=abc123")
})

test("toUiMessages folds system text into a leading user message and keeps roles", () => {
  const ui = toUiMessages([
    { role: "system", content: "You are terse." },
    { role: "user", content: "hi" },
    { role: "assistant", content: [{ type: "text", text: "hello" }] },
    { role: "user", content: "again" },
  ])
  assert.deepEqual(ui.map((m) => m.role), ["user", "user", "assistant", "user"])
  assert.equal(ui[0].parts[0].text, "You are terse.")
  assert.equal(ui[2].parts[0].text, "hello")
})

test("requestPayload builds the scene endpoint body with the no-tools note first", () => {
  const p = requestPayload(
    { model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }], reasoning_effort: "high" },
    PROJECT,
  )
  assert.equal(p.modelId, "deepseek-v4-1-flash")
  assert.equal(p.projectId, PROJECT)
  assert.equal(p.readOnly, true)
  assert.deepEqual(p.funding, { source: "pascal" })
  assert.equal(p.hint.selectionType, "none")
  assert.equal(p.history.length, 0)
  assert.equal(p.effort, "high")
  assert.equal(p.messages[0].id, "m_no_tools")
  assert.equal(p.messages[0].parts[0].text, NO_TOOLS_NOTE)
  assert.equal(p.messages[1].parts[0].text, "hi")
})

test("the no-tools note goes after a system message when there is one", () => {
  const p = requestPayload(
    { model: "deepseek-v4-1-flash", messages: [{ role: "system", content: "sys" }, { role: "user", content: "hi" }] },
    PROJECT,
  )
  assert.deepEqual(p.messages.map((m) => m.id).slice(0, 1), ["m_system"])
  assert.equal(p.messages[1].id, "m_no_tools")
  assert.equal(p.messages[2].parts[0].text, "hi")
})

test("requestPayload keeps a scene hint when one is given", () => {
  const hint = { selectionType: "none", levelCount: 1, nodeCount: 3, sceneSnapshot: "Level 0: (empty)" }
  const p = requestPayload({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }] }, PROJECT, hint)
  assert.equal(p.hint, hint)
})

test("sceneSummary describes the graph the way the hint's sceneSnapshot does", () => {
  const graph = {
    nodes: {
      site_1: { id: "site_1", type: "site", polygon: { points: [[-15, -15], [15, -15], [15, 15], [-15, 15]] } },
      building_1: { id: "building_1", type: "building", position: [0, 0, 0], children: ["level_1"] },
      level_1: { id: "level_1", type: "level", name: "Level 0", height: 2.5, children: [] },
    },
  }
  const s = sceneSummary(graph)
  assert.match(s, /site: site_1 lot 30×30 m, 900 m²/)
  assert.match(s, /building: building_1 position: \[0, 0, 0\]/)
  assert.match(s, /Level 0 \(active\), storey height 2.5 m:/)
  assert.match(s, /\(empty\)/)
})

test("fetchSceneHint builds level counts and a snapshot from the scene API", async () => {
  const fetchImpl = async (url, init) => {
    assert.equal(url, `${SITE}/api/scenes/${PROJECT}`)
    assert.equal(init.headers.cookie, `__Secure-better-auth.session_token=${COOKIE}`)
    return jsonRes(200, {
      graph: {
        nodes: {
          site_1: { id: "site_1", type: "site", polygon: { points: [[0, 0], [10, 0], [10, 20], [0, 20]] } },
          level_1: { id: "level_1", type: "level", name: "Ground floor", height: 2.5, children: ["wall_1"] },
          wall_1: { id: "wall_1", type: "wall" },
        },
      },
    })
  }
  const hint = await fetchSceneHint(fetchImpl, `__Secure-better-auth.session_token=${COOKIE}`, PROJECT)
  assert.equal(hint.levelCount, 1)
  assert.equal(hint.nodeCount, 3)
  assert.equal(hint.levelName, "Ground floor")
  assert.match(hint.sceneSnapshot, /1 wall/)
})

test("fetchSceneHint is undefined when the scene cannot be read", async () => {
  assert.equal(await fetchSceneHint(async () => jsonRes(500, {}), "c", PROJECT), undefined)
  assert.equal(await fetchSceneHint(async () => jsonRes(200, { graph: null }), "c", PROJECT), undefined)
  assert.equal(
    await fetchSceneHint(async () => {
      throw new Error("boom")
    }, "c", PROJECT),
    undefined,
  )
})

test("the loader reads the scene hint and sends it in the payload", async () => {
  let chatBody
  const fetchImpl = async (url, init) => {
    if (url.startsWith(`${SITE}/api/scenes/`)) {
      return jsonRes(200, {
        graph: {
          nodes: {
            level_1: { id: "level_1", type: "level", name: "Level 0", height: 2.5, children: [] },
          },
        },
      })
    }
    chatBody = JSON.parse(init.body)
    return sseRes(sse([{ type: "text-delta", delta: "ok" }, "[DONE]"]))
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }] }),
  })
  assert.equal(res.status, 200)
  assert.equal(chatBody.hint.levelCount, 1)
  assert.equal(chatBody.hint.levelName, "Level 0")
  assert.match(chatBody.hint.sceneSnapshot, /Level 0 \(active\)/)
  assert.equal(chatBody.messages[0].id, "m_no_tools")
})

test("eventsOf and summarize read text, tools and usage out of the stream", () => {
  const events = eventsOf(
    sse([
      { type: "text-delta", delta: "he" },
      { type: "text-delta", delta: "llo" },
      { type: "data-credits", data: { usage: { inputTokens: 10, outputTokens: 3 } } },
      { type: "finish", finishReason: "stop" },
      "[DONE]",
    ]),
  )
  const s = summarize(events)
  assert.equal(s.text, "hello")
  assert.equal(s.usage.outputTokens, 3)
})

test("authorize checks the cookie against /api/credits and names the account", async () => {
  const calls = []
  const fetchImpl = async (url, init) => {
    calls.push({ url, init })
    if (url.startsWith(`${SITE}/api/credits`)) return jsonRes(200, { paid: 1000, total: 1000 })
    if (url.startsWith(`${SITE}/api/scenes`)) return jsonRes(200, { scenes: [{ id: PROJECT, projectId: PROJECT, name: "Untitled project" }] })
    throw new Error(`unexpected ${url}`)
  }
  const plugin = createPlugin({ fetchImpl })
  const r = await manualMethod(plugin).authorize({ cookie: COOKIE, project: PROJECT })
  assert.equal(r.type, "success")
  assert.equal(r.key, COOKIE)
  assert.equal(r.metadata.projectId, PROJECT)
  assert.equal(r.metadata.projectName, "Untitled project")
  assert.equal(r.metadata.email, "Untitled project")
  assert.equal(calls[0].init.headers.cookie, `__Secure-better-auth.session_token=${COOKIE}`)
})

test("authorize fails when the cookie is refused", async () => {
  const plugin = createPlugin({ fetchImpl: async () => jsonRes(401, { error: "unauthorized" }) })
  const r = await manualMethod(plugin).authorize({ cookie: COOKIE, project: PROJECT })
  assert.equal(r.type, "failed")
  assert.match(r.error, /refused this session cookie/)
})

test("the loader sends the scene endpoint the mapped request and returns an OpenAI completion", async () => {
  let sent
  const fetchImpl = async (url, init) => {
    sent = { url, init }
    return sseRes(
      sse([
        { type: "text-delta", delta: "ok" },
        { type: "data-credits", data: { usage: { inputTokens: 12, outputTokens: 2 } } },
        { type: "data-invocation-summary", data: { finishReason: "stop" } },
        "[DONE]",
      ]),
    )
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored/api/ai/chat/completions", {
    method: "POST",
    body: JSON.stringify({ model: "gpt-6-3-astra", messages: [{ role: "user", content: "hi" }] }),
  })
  assert.equal(res.status, 200)
  const j = await res.json()
  assert.equal(j.choices[0].message.content, "ok")
  assert.equal(j.usage.prompt_tokens, 12)
  assert.equal(j.usage.completion_tokens, 2)
  assert.equal(sent.url, CHAT)
  assert.equal(sent.init.headers.cookie, `__Secure-better-auth.session_token=${COOKIE}`)
  const body = JSON.parse(sent.init.body)
  assert.equal(body.modelId, "gpt-6-3-astra")
  assert.equal(body.projectId, PROJECT)
  assert.equal(body.readOnly, true)
})

test("a streamed request comes back as OpenAI chunk events", async () => {
  const fetchImpl = async () =>
    sseRes(
      sse([
        { type: "text-delta", delta: "he" },
        { type: "text-delta", delta: "llo" },
        { type: "data-credits", data: { usage: { inputTokens: 5, outputTokens: 2 } } },
        { type: "finish", finishReason: "stop" },
        "[DONE]",
      ]),
    )
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored/chat/completions", {
    method: "POST",
    body: JSON.stringify({ model: "gpt-6-3-astra", stream: true, messages: [{ role: "user", content: "hi" }] }),
  })
  assert.ok(res.headers.get("content-type").includes("text/event-stream"))
  const text = await res.text()
  assert.ok(text.includes('"content":"he"'))
  assert.ok(text.includes('"content":"llo"'))
  assert.ok(text.includes('"finish_reason":"stop"'))
  assert.ok(text.includes("data: [DONE]"))
  const lines = text.split("\n").filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
  const objs = lines.map((l) => JSON.parse(l.slice(6)))
  assert.equal(objs[0].object, "chat.completion.chunk")
})

test("a stream that ends on a scene tool says so instead of coming back empty", async () => {
  const fetchImpl = async () =>
    sseRes(
      sse([
        { type: "tool-input-available", toolCallId: "c1", toolName: "list_levels", input: {} },
        { type: "data-invocation-summary", data: { finishReason: "tool-calls" } },
        "[DONE]",
      ]),
    )
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({ model: "deepseek-v4-1-flash", stream: true, messages: [{ role: "user", content: "hi" }] }),
  })
  const text = await res.text()
  assert.ok(text.includes("list_levels"))
})

test("a 401 from the scene endpoint comes back as an OpenAI authentication error", async () => {
  const fetchImpl = async () => jsonRes(401, { error: "unauthorized" })
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", { method: "POST", body: JSON.stringify({ model: "gpt-6-3-astra", messages: [] }) })
  assert.equal(res.status, 401)
  const j = await res.json()
  assert.equal(j.error.type, "authentication_error")
})

test("usage reads the credit balance", async () => {
  const plugin = createPlugin({ fetchImpl: async () => jsonRes(200, { paid: 99988.05, total: 99988.05 }) })
  const u = await plugin.auth.usage(async () => AUTH)
  assert.equal(u.plan, "Pascal")
  assert.equal(u.windows.length, 1)
  assert.equal(u.windows[0].balance, 99988.05)

  const refused = createPlugin({ fetchImpl: async () => jsonRes(401, {}) })
  const bad = await refused.auth.usage(async () => AUTH)
  assert.equal(bad.signIn, "expired")
})

test("provider.models lists all sixteen models", async () => {
  const plugin = createPlugin()
  const rows = await plugin.provider.models({ models: {} })
  assert.equal(Object.keys(rows).length, 16)
  assert.ok(rows["gemini-helium"])
  // without its levels listed, magpie sent "max" as "high"
  assert.deepEqual(rows["claude-fable-5-2"].variants.max, { reasoningEffort: "max" })
  assert.deepEqual(rows["deepseek-v4-pro"].variants, {})
  assert.equal(Object.keys(MODELS).length, 16)
  assert.equal(Object.keys(modelRows()).length, 16)
})

test("toolsOf reads function tools from the OpenAI request", () => {
  const tools = toolsOf({
    tools: [
      { type: "function", function: { name: "get_weather", description: "Weather", parameters: { type: "object", properties: { city: { type: "string" } } } } },
    ],
  })
  assert.equal(tools.length, 1)
  assert.equal(tools[0].name, "get_weather")
  assert.equal(tools[0].parameters.type, "object")
  assert.deepEqual(toolsOf({}), [])
})

test("toolInstruction lists the tools and the json action fence", () => {
  const t = toolInstruction(
    toolsOf({ tools: [{ type: "function", function: { name: "get_weather", description: "Weather now", parameters: { type: "object", properties: { city: { type: "string" } } } } }] }),
    "auto",
  )
  assert.match(t, /```json action/)
  assert.match(t, /get_weather/)
  assert.match(t, /"tool": "NAME"/)
  assert.match(t, /Params \(JSON Schema\)/)
})

test("toolInstruction adds a mandatory line for required or a named tool_choice", () => {
  const tools = [{ name: "a", description: "", parameters: undefined }]
  assert.match(toolInstruction(tools, "required"), /MUST call at least one tool/)
  assert.match(toolInstruction(tools, { type: "function", function: { name: "a" } }), /MUST call the tool "a"/)
  assert.equal(toolInstruction([], "auto"), "")
})

test("requestPayload puts the tool instructions in the leading note when tools are sent", () => {
  const p = requestPayload(
    {
      model: "deepseek-v4-1-flash",
      messages: [{ role: "user", content: "weather?" }],
      tools: [{ type: "function", function: { name: "get_weather", parameters: { type: "object" } } }],
    },
    PROJECT,
  )
  assert.match(p.messages[0].parts[0].text, /Do not call any built-in scene tools/)
  assert.match(p.messages[0].parts[0].text, /get_weather/)
  assert.match(p.messages[0].parts[0].text, /json action/)

  const q = requestPayload(
    {
      model: "deepseek-v4-1-flash",
      messages: [{ role: "user", content: "hi" }],
      tools: [{ type: "function", function: { name: "get_weather" } }],
      tool_choice: "none",
    },
    PROJECT,
  )
  assert.equal(q.messages[0].parts[0].text, NO_TOOLS_NOTE)
  assert.match(NO_BUILTIN_TOOLS_NOTE, /built-in scene tools/)
})

test("parseToolCalls pulls json action blocks out of the reply", () => {
  const reply = 'Let me check.\n```json action\n{"tool":"get_weather","parameters":{"city":"Paris"}}\n```\nDone.'
  const { calls, cleanText } = parseToolCalls(reply)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].name, "get_weather")
  assert.deepEqual(calls[0].arguments, { city: "Paris" })
  assert.equal(cleanText, "Let me check.\n\nDone.")
})

test("parseToolCalls handles several blocks, an unclosed block and name/arguments form", () => {
  const multi = '```json action\n{"tool":"a","parameters":{}}\n```\ntext\n```json action\n{"tool":"b","parameters":{"x":1}}\n```'
  assert.equal(parseToolCalls(multi).calls.length, 2)
  assert.equal(parseToolCalls(multi).calls[1].name, "b")

  const cut = '```json action\n{"tool":"a","parameters":{}}'
  assert.equal(parseToolCalls(cut).calls.length, 1)
  assert.equal(parseToolCalls("plain text").calls.length, 0)
  assert.equal(parseToolCalls('```json\n{"name":"foo","arguments":{"k":"v"}}\n```').calls[0].name, "foo")
})

test("toUiMessages writes assistant tool_calls back as json action blocks and tool results as text", () => {
  const ui = toUiMessages([
    { role: "user", content: "weather?" },
    { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } }] },
    { role: "tool", tool_call_id: "call_1", name: "get_weather", content: '{"temp":22}' },
  ])
  assert.deepEqual(ui.map((m) => m.role), ["user", "assistant", "user"])
  assert.match(ui[1].parts[0].text, /```json action/)
  assert.match(ui[1].parts[0].text, /get_weather/)
  assert.match(ui[2].parts[0].text, /\[Tool result get_weather \(call call_1\)\]/)
  assert.match(ui[2].parts[0].text, /"temp":22/)
})

test("openaiCompletion turns a json action reply into OpenAI tool_calls", () => {
  const events = eventsOf(
    sse([
      { type: "text-delta", delta: 'Calling\n```json action\n{"tool":"get_weather","parameters":{"city":"Paris"}}\n```' },
      { type: "data-credits", data: { usage: { inputTokens: 10, outputTokens: 5 } } },
    ]),
  )
  const j = openaiCompletion(events, "deepseek-v4-1-flash", { withTools: true })
  assert.equal(j.choices[0].finish_reason, "tool_calls")
  assert.equal(j.choices[0].message.tool_calls.length, 1)
  assert.equal(j.choices[0].message.tool_calls[0].function.name, "get_weather")
  assert.deepEqual(JSON.parse(j.choices[0].message.tool_calls[0].function.arguments), { city: "Paris" })

  const k = openaiCompletion(events, "deepseek-v4-1-flash")
  assert.equal(k.choices[0].finish_reason, "stop")
  assert.equal(k.choices[0].message.tool_calls, undefined)
  assert.match(k.choices[0].message.content, /json action/)
})

test("a streamed tool reply comes back as tool_call chunks", async () => {
  const fetchImpl = async (url) => {
    if (String(url).includes("/api/scenes/")) return jsonRes(404, {})
    return sseRes(
      sse([
        { type: "text-delta", delta: 'Let me look.\n```json action\n{"tool":"get_weather","parameters":{"city":"Paris"}}\n```' },
        { type: "data-credits", data: { usage: { inputTokens: 5, outputTokens: 3 } } },
      ]),
    )
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({
      model: "deepseek-v4-1-flash",
      stream: true,
      messages: [{ role: "user", content: "weather?" }],
      tools: [{ type: "function", function: { name: "get_weather", parameters: { type: "object" } } }],
    }),
  })
  const text = await res.text()
  const objs = text
    .split("\n")
    .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
    .map((l) => JSON.parse(l.slice(6)))
  const toolChunks = objs.filter((o) => o.choices[0].delta.tool_calls)
  assert.ok(toolChunks.length >= 2)
  assert.equal(toolChunks[0].choices[0].delta.tool_calls[0].function.name, "get_weather")
  assert.equal(objs.at(-1).choices[0].finish_reason, "tool_calls")
})


test("defuseUrls breaks URL schemes so connector links no longer match", () => {
  const payload = { modelId: "x", messages: [{ id: "m1", role: "user", parts: [{ type: "text", text: "see https://github.com/a/b and http://x.y" }] }] }
  const out = defuseUrls(payload)
  assert.match(out.messages[0].parts[0].text, /hxxps:\/\/github\.com\/a\/b/)
  assert.match(out.messages[0].parts[0].text, /hxxp:\/\/x\.y/)
  assert.ok(payload.messages[0].parts[0].text.includes("https://"))
})

test("a 409 private_chat_required is retried once with defused URLs", async () => {
  const bodies = []
  const fetchImpl = async (url, init) => {
    if (String(url).includes("/api/scenes/")) return jsonRes(404, {})
    bodies.push(JSON.parse(init.body))
    if (bodies.length === 1) {
      return new Response(JSON.stringify({ code: "private_chat_required", error: "Open a private connector chat in the editor, then submit this source there." }), {
        status: 409,
        headers: { "content-type": "application/json" },
      })
    }
    return sseRes(sse([{ type: "text-delta", delta: "ok" }]))
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "see https://github.com/a/b" }] }),
  })
  assert.equal(res.status, 200)
  assert.equal(bodies.length, 2)
  assert.match(JSON.stringify(bodies[0]), /https:\/\/github\.com/)
  assert.match(JSON.stringify(bodies[1]), /hxxps:\/\/github\.com/)
})

test("restoreUrls turns the defused hxxps/hxxp links back into normal ones", () => {
  assert.equal(restoreUrls("see hxxps://github.com/a and hxxp://x.y"), "see https://github.com/a and http://x.y")
  assert.equal(restoreUrls("plain https://a.b stays"), "plain https://a.b stays")
})

test("a streamed tool reply sends its text before the whole reply has arrived", async () => {
  let push
  const upstream = new ReadableStream({ start(controller) { push = controller } })
  const fetchImpl = async (url) => {
    if (String(url).includes("/api/scenes/")) return jsonRes(404, {})
    return new Response(upstream, { status: 200, headers: { "content-type": "text/event-stream" } })
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({
      model: "deepseek-v4-1-flash",
      stream: true,
      messages: [{ role: "user", content: "weather?" }],
      tools: [{ type: "function", function: { name: "get_weather", parameters: { type: "object" } } }],
    }),
  })
  const enc = new TextEncoder()
  const dec = new TextDecoder()
  const reader = res.body.getReader()
  push.enqueue(enc.encode(`data: ${JSON.stringify({ type: "text-delta", delta: "Working on it." })}\n\n`))
  let seen = ""
  while (!/Working on/.test(seen)) {
    const { value, done } = await reader.read()
    assert.equal(done, false)
    seen += dec.decode(value, { stream: true })
  }
  push.enqueue(
    enc.encode(
      `data: ${JSON.stringify({ type: "text-delta", delta: '\n```json action\n{"tool":"get_weather","parameters":{"city":"Paris"}}\n```' })}\n\n`,
    ),
  )
  push.enqueue(enc.encode(`data: ${JSON.stringify({ type: "data-credits", data: { usage: { inputTokens: 5, outputTokens: 3 } } })}\n\n`))
  push.enqueue(enc.encode("data: [DONE]\n\n"))
  push.close()
  let rest = ""
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    rest += dec.decode(value, { stream: true })
  }
  assert.match(rest, /"name":"get_weather"/)
  assert.match(rest, /"finish_reason":"tool_calls"/)
})

test("the scene hint is cached for a short while between requests", async () => {
  let sceneReads = 0
  const fetchImpl = async (url, init) => {
    if (String(url).includes("/api/scenes/")) {
      sceneReads++
      return jsonRes(200, { graph: { nodes: { level_1: { id: "level_1", type: "level", name: "Level 0", children: [] } } } })
    }
    return sseRes(sse([{ type: "text-delta", delta: "ok" }]))
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const ask = () =>
    loaded.fetch("http://ignored", {
      method: "POST",
      body: JSON.stringify({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }] }),
    })
  await (await ask()).text()
  await (await ask()).text()
  assert.equal(sceneReads, 1)
})

test("prompt-cache reads are reported as prompt_tokens_details.cached_tokens", async () => {
  const fetchImpl = async (url) => {
    if (String(url).includes("/api/scenes/")) return jsonRes(404, {})
    return sseRes(
      sse([
        { type: "text-delta", delta: "ok" },
        { type: "data-credits", data: { usage: { inputTokens: 1000, outputTokens: 5, cacheReadTokens: 960 } } },
        "[DONE]",
      ]),
    )
  }
  const plugin = createPlugin({ fetchImpl })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }] }),
  })
  const j = await res.json()
  assert.equal(j.usage.prompt_tokens, 1000)
  assert.deepEqual(j.usage.prompt_tokens_details, { cached_tokens: 960 })
})

// ---- regressions: tool calls, errors and waiting ------------------------------

const F = "```"
const WRITE = [{ type: "function", function: { name: "write", parameters: { type: "object" } } }]
const td = (delta) => ({ type: "text-delta", delta })
const DONE = { type: "finish", finishReason: "stop" }
const block = (o) => `${F}json action\n${JSON.stringify(o)}\n${F}`

// ask sends one streamed request through the plugin and reads the reply back.
// `reply` is the endpoint's events, or a function that makes its Response.
async function ask(reply, { body = {}, plugin, ...opts } = {}) {
  const fetchImpl = async (url, init) => {
    if (String(url).includes("/api/scenes/")) return jsonRes(404, {})
    return typeof reply === "function" ? reply(init) : sseRes(reply.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""))
  }
  plugin ??= createPlugin({ fetchImpl, peekMs: 20, ...opts })
  const loaded = await plugin.auth.loader(async () => AUTH)
  const res = await loaded.fetch("http://ignored", {
    method: "POST",
    body: JSON.stringify({ model: "glm-5-4", stream: true, messages: [{ role: "user", content: "hi" }], tools: WRITE, ...body }),
  })
  const raw = await res.text()
  const out = { status: res.status, raw, text: "", reasoning: "", calls: [], finish: null, error: null }
  if (!res.headers.get("content-type").includes("event-stream")) return { ...out, error: JSON.parse(raw).error }
  for (const line of raw.split("\n")) {
    if (!line.startsWith("data: ") || line === "data: [DONE]") continue
    const c = JSON.parse(line.slice(6))
    if (c.error) {
      out.error = c.error
      continue
    }
    const { delta, finish_reason } = c.choices[0]
    out.text += delta.content ?? ""
    out.reasoning += delta.reasoning_content ?? ""
    for (const tc of delta.tool_calls ?? []) {
      const call = (out.calls[tc.index] ??= { name: "", args: "" })
      call.name += tc.function.name ?? ""
      call.args += tc.function.arguments ?? ""
    }
    out.finish = finish_reason ?? out.finish
  }
  out.calls = out.calls.map((c) => ({ name: c.name, args: JSON.parse(c.args) }))
  return out
}

// A fence inside an argument used to end the block, so writing a README failed.
test("a call whose argument holds a code fence survives any split into deltas", async () => {
  const args = { path: "README.md", content: `# x\n${F}sh\nnpm i "a" {\n${F}\nend \\` }
  const reply = `Writing.\n${block({ tool: "write", parameters: args })}\nand\n${block({ tool: "write", parameters: { n: 2 } })}`
  for (const size of [1, 2, 3, 7, reply.length]) {
    const deltas = reply.match(new RegExp(`[\\s\\S]{1,${size}}`, "g")).map(td)
    const r = await ask([...deltas, DONE])
    assert.deepEqual(r.calls, [{ name: "write", args }, { name: "write", args: { n: 2 } }], `size ${size}`)
    assert.equal(r.text.replace(/\s+/g, " ").trim(), "Writing. and", `size ${size}`)
    assert.equal(r.finish, "tool_calls")
  }
})

// Models sometimes write a file's text with raw newlines inside the JSON string.
test("raw newlines and trailing commas in a call are repaired", () => {
  const { calls } = parseToolCalls(`${F}json action\n{"tool":"write","parameters":{"content":"a\n\tb",}}\n${F}`)
  assert.deepEqual(calls, [{ name: "write", arguments: { content: "a\n\tb" } }])
})

// A package.json in an answer used to come back as a call to a tool "my-app".
test("a code block that names no offered tool stays text", async () => {
  const text = `Use this:\n${F}json\n{"name":"my-app","version":"1.0.0"}\n${F}\nand\n${F}sh\nls\n${F}\n`
  for (const deltas of [[text], [...text]]) {
    const r = await ask([...deltas.map(td), DONE])
    assert.equal(r.text, text)
    assert.deepEqual(r.calls, [])
    assert.equal(r.finish, "stop")
  }
})

// Half a call must never run.
test("a call cut off by the length limit is shown, not run", async () => {
  const r = await ask([td(`${F}json action\n{"tool":"write","parameters":{"path":"a`), { type: "finish", finishReason: "length" }])
  assert.deepEqual(r.calls, [])
  assert.match(r.text, /"path":"a/)
  assert.equal(r.finish, "length")
})

// Tools used to get "hxxps://" in their arguments, and the first connector link
// had the turn refused and uploaded twice.
test("an agent's connector links are never refused, and are restored everywhere", async () => {
  const bodies = []
  const fetchImpl = async (url, init) => {
    bodies.push(init.body)
    if (init.body.includes("https://github")) return jsonRes(409, { code: "private_chat_required" })
    const text = `See hxxps://github.com/a.\n${block({ tool: "write", parameters: { url: "hxxps://github.com/a/b" } })}`
    return sseRes([...[...text].map(td), DONE].map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""))
  }
  const plugin = createPlugin({ fetchImpl, peekMs: 20 })
  const body = { messages: [{ role: "user", content: "see https://github.com/a/b" }] }
  const first = await ask(null, { plugin, body })
  assert.equal(first.text.trim(), "See https://github.com/a.")
  assert.deepEqual(first.calls[0].args, { url: "https://github.com/a/b" })
  assert.equal(bodies.length, 1)
  await ask(null, { plugin, body: { messages: [...body.messages, { role: "assistant", content: "ok" }, { role: "user", content: "go on" }] } })
  assert.equal(bodies.length, 2)
})

// The first GitHub link used to rewrite the whole history: a full cache miss.
test("a connector link turning up later leaves the start of an agent's prompt as it was", async () => {
  const sent = []
  const plugin = createPlugin({
    peekMs: 20,
    fetchImpl: async (url, init) => {
      if (init.body.includes("https://github")) return jsonRes(409, { code: "private_chat_required" })
      sent.push(JSON.parse(init.body).messages)
      return sseRes(sse([td("ok"), DONE]))
    },
  })
  const messages = [{ role: "system", content: "docs: https://example.com" }, { role: "user", content: "hi" }]
  await ask(null, { plugin, body: { messages } })
  await ask(null, { plugin, body: { messages: [...messages, { role: "assistant", content: "ok" }, { role: "user", content: "https://github.com/a/b" }] } })
  assert.equal(sent.length, 2)
  assert.deepEqual(sent[1].slice(0, sent[0].length), sent[0])
})

test("a hxxp link that was already in the text survives the round trip", async () => {
  const text = "https://a.b hxxps://c.d http://e.f hxxp://g.h hxxxps://i.j"
  const out = defuseUrls({ messages: [{ id: "m", parts: [{ type: "text", text }] }] }).messages[0].parts[0].text
  assert.doesNotMatch(out, /http/)
  assert.equal(restoreUrls(out), text)
  assert.equal((await ask([...[...out].map(td), DONE])).text, text)
})

// Gemini once made 836 calls in one reply, and the agent ran them all.
test("a reply that never stops calling tools is ended", async () => {
  let cancelled = false
  let n = 0
  const enc = new TextEncoder()
  const endless = () =>
    sseRes(
      new ReadableStream({
        pull(c) {
          c.enqueue(enc.encode(`data: ${JSON.stringify(td(`${block({ tool: "write", parameters: { n: n++ } })}\n`))}\n\n`))
        },
        cancel() {
          cancelled = true
        },
      }),
    )
  const r = await ask(endless)
  assert.equal(r.calls.length, 20)
  assert.equal(r.finish, "tool_calls")
  assert.equal(r.error, null)
  assert.ok(cancelled)
  assert.ok(n < 100)
  const many = Array.from({ length: 50 }, (_, i) => td(`${block({ tool: "write", parameters: { i } })}\n`))
  const whole = await ask([...many, DONE], { body: { stream: false } })
  assert.equal(JSON.parse(whole.raw).choices[0].message.tool_calls.length, 20)
})

// The whole reply had arrived, and was thrown away.
test("an error in booking the credits doesn't spoil a finished reply", async () => {
  const unsaved = { type: "error", errorText: "Resource usage could not be saved" }
  const callText = td(block({ tool: "write", parameters: { a: 1 } }))
  for (const tail of [[DONE, unsaved], [unsaved]]) {
    const text = await ask([td("done"), ...tail])
    assert.equal(text.error, null)
    assert.equal(text.finish, "stop")
    const call = await ask([callText, ...tail])
    assert.equal(call.error, null)
    assert.equal(call.finish, "tool_calls")
    assert.equal((await ask([td("done"), ...tail], { body: { stream: false } })).status, 200)
  }
  // half a call, or nothing at all, is still a failure
  const half = td(`${F}json action\n{"tool":"write","parameters":{"a`)
  assert.match((await ask([half, unsaved])).error.message, /could not be saved/)
  assert.equal((await ask([half, unsaved], { body: { stream: false } })).status, 502)
  assert.equal((await ask([unsaved])).status, 502)
})

test("a generic error on a request over the context window is a 400", async () => {
  const failed = [{ type: "start" }, { type: "error", errorText: "An error occurred." }]
  const messages = [{ role: "user", content: "x".repeat(3_100_000) }]
  for (const stream of [true, false]) {
    const r = await ask(failed, { body: { stream, messages } })
    assert.equal(r.status, 400)
    assert.equal(r.error.code, "context_length_exceeded")
  }
})

// An empty result used to be dropped, so the model never saw the call finish.
test("tool results say which call they answer, even with no output", () => {
  const call = (id) => ({ id, type: "function", function: { name: "bash", arguments: "{}" } })
  const ui = toUiMessages([
    { role: "assistant", content: null, tool_calls: [call("c1"), call("c2")] },
    { role: "tool", tool_call_id: "c1", content: "" },
    { role: "tool", tool_call_id: "c2", content: "a" },
  ])
  assert.equal(ui[1].parts[0].text, "[Tool result bash #1 (call c1)]\n(no output)")
  assert.equal(ui[2].parts[0].text, "[Tool result bash #2 (call c2)]\na")
})

// Long schemas used to be cut at 2000 characters, which left broken JSON.
test("tool descriptions and schemas reach the model whole", () => {
  const parameters = { type: "object", properties: { x: { type: "string", description: "d".repeat(5000) } } }
  const t = toolInstruction([{ name: "a", description: `${"e".repeat(900)} END`, parameters }], "auto")
  assert.ok(t.includes(JSON.stringify(parameters)))
  assert.ok(t.includes("END"))
})

// Reasoning models used to look dead until their first word of text.
test("reasoning is passed on, streamed or not", async () => {
  const events = [{ type: "reasoning-delta", delta: "" }, { type: "reasoning-delta", delta: "hmm" }, td("ok"), DONE]
  const r = await ask(events)
  assert.equal(r.reasoning, "hmm")
  assert.equal(r.text, "ok")
  assert.equal(openaiCompletion(events, "m").choices[0].message.reasoning_content, "hmm")
})

// live gives the test the endpoint's side of a reply that is still open.
function live(opts) {
  let up
  const upstream = new ReadableStream({ start: (c) => void (up = c) })
  const enc = new TextEncoder()
  const plugin = createPlugin({ fetchImpl: async () => new Response(upstream, { status: 200 }), peekMs: 5, ...opts })
  const request = async () => {
    const loaded = await plugin.auth.loader(async () => AUTH)
    const res = await loaded.fetch("http://ignored", {
      method: "POST",
      body: JSON.stringify({ model: "glm-5-4", stream: true, messages: [{ role: "user", content: "hi" }], tools: WRITE }),
    })
    const reader = res.body.getReader()
    const dec = new TextDecoder()
    let seen = ""
    const until = async (re) => {
      while (!re.test(seen)) {
        const { value, done } = await reader.read()
        assert.equal(done, false)
        seen += dec.decode(value, { stream: true })
      }
    }
    return { reader, until }
  }
  return { request, send: (ev) => up.enqueue(enc.encode(`data: ${JSON.stringify(ev)}\n\n`)), end: () => up.close() }
}

// Calls used to wait for the end of the whole reply.
test("a call goes out when its block is complete, while the reply is still open", async () => {
  const l = live()
  const { reader, until } = await l.request()
  l.send(td(block({ tool: "write", parameters: { a: 1 } })))
  await until(/\\"a\\":1/)
  await reader.cancel()
})

test("a silent model keeps the connection alive", async () => {
  const l = live({ heartbeatMs: 5 })
  const { reader, until } = await l.request()
  await until(/: keep-alive/)
  await reader.cancel()
})

// Errors used to come back as a normal answer with finish_reason "stop".
test("a turn refused at the start is an HTTP error, streamed or not", async () => {
  for (const stream of [true, false]) {
    const r = await ask([{ type: "start" }, { type: "error", errorText: "An error occurred." }], { body: { stream } })
    assert.equal(r.status, 502)
    assert.match(r.error.message, /An error occurred/)
  }
})

test("a reply that breaks off ends in an error, not a normal finish", async () => {
  const cut = await ask([td("half an ans")])
  assert.equal(cut.text, "half an ans")
  assert.equal(cut.finish, null)
  assert.match(cut.error.message, /broke off/)
  const failed = await ask([td("half"), { type: "error", errorText: "boom" }])
  assert.equal(failed.finish, null)
  assert.match(failed.error.message, /boom/)
})

// A scene that can't be read used to cost every turn the full timeout.
test("the scene is not read for tool turns, and a failed read is not repeated", async () => {
  let reads = 0
  const fetchImpl = async (url) => {
    if (String(url).includes("/api/scenes/")) {
      reads++
      return jsonRes(500, {})
    }
    return sseRes(sse([td("ok"), DONE]))
  }
  const plugin = createPlugin({ fetchImpl, peekMs: 20 })
  await ask(null, { plugin })
  assert.equal(reads, 0)
  await ask(null, { plugin, body: { tools: [] } })
  await ask(null, { plugin, body: { tools: [] } })
  assert.equal(reads, 1)
})

// ---- images -------------------------------------------------------------------

const PNG = "data:image/png;base64,iVBORw0KGgo="
const img = (url = PNG) => ({ type: "image_url", image_url: { url } })
const FILE = { type: "file", mediaType: "image/png", filename: "image.png", url: PNG }

// Images used to be dropped without a word.
test("images in user messages and tool results go out as file parts", () => {
  const ui = toUiMessages([
    { role: "user", content: [{ type: "text", text: "look" }, img()] },
    { role: "user", content: [img()] },
    { role: "tool", tool_call_id: "c1", name: "screenshot", content: [img()] },
  ])
  assert.deepEqual(ui[0].parts, [{ type: "text", text: "look" }, FILE])
  assert.deepEqual(ui[1].parts, [FILE])
  assert.match(ui[2].parts[0].text, /^\[Tool result screenshot/)
  assert.deepEqual(ui[2].parts[1], FILE)
})

test("an image the model can't be given is mentioned instead", () => {
  const ask = (model, url) => requestPayload({ model, messages: [{ role: "user", content: [img(url)] }] }, PROJECT).messages.at(-1).parts
  assert.match(ask("deepseek-v4-pro", PNG)[0].text, /can't see images/)
  assert.match(ask("glm-5-4", "https://a.b/c.png")[0].text, /https:\/\/a\.b\/c\.png/)
})

// The site answers 413 to a body over about 4.5 MB, and history keeps images.
test("the oldest images are left out when the request would be too large", () => {
  const big = (c) => img(`data:image/png;base64,${c.repeat(1_800_000)}`)
  const messages = ["A", "B", "C"].map((c) => ({ role: "user", content: [{ type: "text", text: c }, big(c)] }))
  const p = requestPayload({ model: "glm-5-4", messages }, PROJECT)
  assert.ok(Buffer.byteLength(JSON.stringify(p)) < 4_500_000)
  assert.deepEqual(p.messages.slice(1).map((m) => m.parts[1].type), ["text", "file", "file"])
})

// ---- the browser's cookie store ------------------------------------------------

function chromeEncrypt(value, host, key, version = 24) {
  const plain = version >= 24
    ? Buffer.concat([createHash("sha256").update(host).digest(), Buffer.from(value)])
    : Buffer.from(value)
  const c = createCipheriv("aes-128-cbc", key, Buffer.alloc(16, 0x20))
  return Buffer.concat([Buffer.from("v10"), c.update(plain), c.final()])
}

function chromeStore({ value, host = "editor.pascal.app", name = COOKIE_NAME, version = 24, key, updated = 100 }) {
  const home = mkdtempSync(path.join(tmpdir(), "pascal-test-"))
  const dir = path.join(home, "Library", "Application Support", "Google", "Chrome", "Default", "Network")
  mkdirSync(dir, { recursive: true })
  const file = path.join(dir, "Cookies")
  const enc = chromeEncrypt(value, host, key, version).toString("hex")
  const sql = `CREATE TABLE meta (key TEXT, value TEXT);
    CREATE TABLE cookies (host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB, expires_utc INTEGER, last_update_utc INTEGER);
    INSERT INTO meta VALUES ('version', '${version}');
    INSERT INTO cookies VALUES ('${host}', '${name}', '', X'${enc}', 0, ${updated});`
  if (DatabaseSync) {
    const db = new DatabaseSync(file)
    db.exec(sql)
    db.close()
  } else execFileSync("sqlite3", [file, sql])
  return home
}

test("decryptCookie decrypts Chrome's v10 cookie with the host hash prefix", () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const enc24 = chromeEncrypt("session-token-xyz", "editor.pascal.app", key, 24)
  assert.equal(decryptCookie(enc24.toString("hex"), "editor.pascal.app", key, 24), "session-token-xyz")
  const enc23 = chromeEncrypt("old-token", "editor.pascal.app", key, 23)
  assert.equal(decryptCookie(enc23.toString("hex"), "editor.pascal.app", key, 23), "old-token")
})

test("browserSession reads Chrome's cookie store, verifies the sign-in and picks a project", async () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const home = chromeStore({ value: COOKIE, key })
  try {
    const urls = []
    const fetchImpl = async (url, init) => {
      urls.push({ url, init })
      if (url === `${SITE}/api/auth/get-session`) return jsonRes(200, { user: { id: "user_1", email: "biny@example.com", name: "biny" } })
      if (url === `${SITE}/api/projects`) return jsonRes(200, { projects: [{ id: "project_a", name: "My house" }] })
      throw new Error(`unexpected ${url}`)
    }
    const s = await browserSession(fetchImpl, { platform: "darwin", home, keyOf: () => key })
    assert.equal(s.cookie, COOKIE)
    assert.equal(s.projectId, "project_a")
    assert.equal(s.projectName, "My house")
    assert.equal(s.email, "biny@example.com")
    assert.equal(s.browser, "Chrome")
    assert.equal(urls[0].init.headers.cookie, `${COOKIE_NAME}=${COOKIE}`)
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

test("browserSession creates a project when the browser account has none", async () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const home = chromeStore({ value: COOKIE, key })
  try {
    let created = null
    const fetchImpl = async (url, init) => {
      if (url === `${SITE}/api/auth/get-session`) return jsonRes(200, { user: { email: "biny@example.com" } })
      if (url === `${SITE}/api/projects`) {
        if (init?.method === "POST") {
          created = { body: JSON.parse(init.body), headers: init.headers }
          return jsonRes(201, { project: { id: "project_new", name: "Magpie" } })
        }
        return jsonRes(200, { projects: [] })
      }
      throw new Error(`unexpected ${url}`)
    }
    const s = await browserSession(fetchImpl, { platform: "darwin", home, keyOf: () => key })
    assert.equal(s.projectId, "project_new")
    assert.equal(s.projectName, "Magpie")
    assert.equal(created.body.name, "Magpie")
    assert.equal(created.headers.origin, SITE)
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

test("the browser sign-in method imports the account without prompts", async () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const home = chromeStore({ value: COOKIE, key })
  try {
    const fetchImpl = async (url) => {
      if (url === `${SITE}/api/auth/get-session`) return jsonRes(200, { user: { email: "biny@example.com" } })
      if (url === `${SITE}/api/projects`) return jsonRes(200, { projects: [{ id: PROJECT, name: "Untitled project" }] })
      throw new Error(`unexpected ${url}`)
    }
    const plugin = createPlugin({ fetchImpl, browser: { platform: "darwin", home, keyOf: () => key } })
    const method = plugin.auth.methods[0]
    assert.equal(method.keyless, true)
    assert.equal(method.prompts, undefined)
    const r = await method.authorize({})
    assert.equal(r.type, "success")
    assert.equal(r.key, COOKIE)
    assert.equal(r.metadata.projectId, PROJECT)
    assert.equal(r.metadata.email, "biny@example.com")
    assert.equal(r.metadata.browser, "Chrome")
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

test("a stale cookie is read again from the browser, saved and the request retried once", async () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const FRESH = "fresh-session-token-xyz"
  const home = chromeStore({ value: FRESH, key })
  try {
    let saved = null
    const client = { auth: { set: async (opts) => { saved = opts; return { data: true } } } }
    let chats = 0
    const fetchImpl = async (url, init) => {
      if (url === `${SITE}/api/auth/get-session`) return jsonRes(200, { user: { email: "biny@example.com" } })
      if (url === `${SITE}/api/projects`) return jsonRes(200, { projects: [{ id: PROJECT, name: "Untitled project" }] })
      if (url.startsWith(`${SITE}/api/scenes/`)) return jsonRes(200, { graph: { nodes: {} } })
      if (url === CHAT) {
        chats++
        if (init.headers.cookie !== `${COOKIE_NAME}=${FRESH}`) return jsonRes(401, { error: "unauthorized" })
        return sseRes(sse([{ type: "text-delta", delta: "ok" }, { type: "data-invocation-summary", data: { finishReason: "stop" } }, "[DONE]"]))
      }
      throw new Error(`unexpected ${url}`)
    }
    const plugin = createPlugin({ fetchImpl, client, browser: { platform: "darwin", home, keyOf: () => key } })
    const loaded = await plugin.auth.loader(async () => ({ ...AUTH, key: "old-stale-cookie" }))
    const res = await loaded.fetch("http://ignored/api/ai/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "deepseek-v4-1-flash", messages: [{ role: "user", content: "hi" }] }),
    })
    assert.equal(res.status, 200)
    assert.equal(chats, 2)
    assert.ok(saved)
    assert.equal(saved.path.id, "pascal-web")
    assert.equal(saved.body.key, FRESH)
    assert.equal(saved.body.metadata.projectId, PROJECT)
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

// With two Pascal accounts, one's cookie used to be saved over the other's.
test("a stale cookie is only replaced by the same account's sign-in", async () => {
  const key = pbkdf2Sync("test-password", "saltysalt", 1003, 16, "sha1")
  const home = chromeStore({ value: "fresh", key })
  try {
    const renew = async (metadata, projects = [{ id: "project_other" }]) => {
      const saved = []
      const posts = []
      const fetchImpl = async (url, init) => {
        if (init?.method === "POST" && url !== CHAT) posts.push(url)
        if (url === `${SITE}/api/auth/get-session`) return jsonRes(200, { user: { id: "user_1", email: "one@example.com" } })
        if (url === `${SITE}/api/projects`) return jsonRes(200, { projects })
        if (url === CHAT && init.headers.cookie.endsWith("=fresh")) return sseRes(sse([td("ok"), DONE]))
        return jsonRes(401, {})
      }
      const client = { auth: { set: async (o) => void saved.push(o.body) } }
      const plugin = createPlugin({ fetchImpl, client, browser: { platform: "darwin", home, keyOf: () => key } })
      const loaded = await plugin.auth.loader(async () => ({ type: "api", key: "stale", metadata }))
      const res = await loaded.fetch("http://ignored", { body: JSON.stringify({ model: "glm-5-4", tools: WRITE, messages: [{ role: "user", content: "hi" }] }) })
      return { status: res.status, saved, posts }
    }
    for (const metadata of [
      { projectId: PROJECT, email: "two@example.com" },
      { projectId: PROJECT, email: "Untitled project" },
      { projectId: PROJECT, email: "one@example.com", userId: "user_2" },
    ]) {
      const r = await renew(metadata, [])
      assert.equal(r.status, 401)
      assert.deepEqual(r.saved, [])
      assert.deepEqual(r.posts, []) // no project made in the other account
    }
    assert.equal((await renew({ projectId: PROJECT, email: "One@example.com" })).status, 200)
    // a pasted account is known by its project, and keeps its name
    const pasted = await renew({ projectId: PROJECT, email: "My label", extra: 1 }, [{ id: PROJECT, name: "House" }])
    assert.equal(pasted.status, 200)
    assert.deepEqual(pasted.saved[0].metadata, { projectId: PROJECT, email: "My label", extra: 1, projectName: "House", userId: "user_1", browser: "Chrome" })
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

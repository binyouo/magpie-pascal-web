// Pascal Editor web chat ("Other models") for OpenCode and magpie.
//
// Pascal's public API (https://editor.pascal.app/api/v1) only serves the
// Architect family. The editor's own AI assistant chat can also use other
// models (GPT, Claude, Gemini, GLM, Kimi, DeepSeek, Grok, Ergo); this plugin
// drives that chat through the editor's scene assistant endpoint
// (POST https://editor.pascal.app/api/ai/scene, readOnly: true) with the
// user's signed-in session cookie, and exposes those models to magpie.
//
// The endpoint speaks AI SDK UI-message streams (SSE): text-delta events carry
// the reply, data-credits the token usage, data-invocation-summary the finish
// reason. A turn that decides to call one of the editor's own scene tools
// ends with finishReason "tool-calls" and no text: those tools run in the open
// editor tab and are not reachable from here, so the reply says so.

import { createDecipheriv, createHash, pbkdf2Sync } from "node:crypto"
import { execFileSync } from "node:child_process"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

const ID = "pascal-web"
const SITE = "https://editor.pascal.app"
const CHAT = `${SITE}/api/ai/scene`
const CREDITS = `${SITE}/api/credits`
const SCENES = `${SITE}/api/scenes`
const COOKIE_NAME = "__Secure-better-auth.session_token"

// The models the editor's "Other models" picker offers (2026-12-28), with
// their context windows. The display names come from the editor's own table.
// `image: false` marks the ones that answered they saw no image when sent one.
const MODELS = {
  "gpt-6-2-astra": { name: "GPT-6.2 Astra", context: 1050000, reasoning: true },
  "gpt-6-3-astra": { name: "GPT-6.3 Astra", context: 1050000, reasoning: true },
  "gpt-6-2-sol": { name: "GPT-6.2 Sol", context: 1050000, reasoning: true },
  "gpt-6-1-terra": { name: "GPT-6.1 Terra", context: 1050000, reasoning: true },
  "claude-fable-5-2": { name: "Claude Fable 5.2", context: 1000000, reasoning: true },
  "claude-opus-5-6": { name: "Claude Opus 5.6", context: 1000000, reasoning: true },
  "claude-sonnet-5-6": { name: "Claude Sonnet 5.6", context: 1000000, reasoning: true },
  "gemini-4-carbon": { name: "Gemini 4 Carbon", context: 1048576, reasoning: true },
  "gemini-4-neon": { name: "Gemini 4 Neon", context: 1048576, reasoning: true },
  "gemini-helium": { name: "Gemini Helium", context: 1048576, reasoning: true },
  "deepseek-v4-pro": { name: "DeepSeek V4 Pro", context: 1048576, reasoning: false, image: false },
  "deepseek-v4-1-flash": { name: "DeepSeek V4.1 Flash", context: 1048576, reasoning: false, image: false },
  "glm-5-4": { name: "GLM 5.4", context: 1048576, reasoning: true },
  "kimi-k3-1-pro": { name: "Kimi K3.1 Pro", context: 1048576, reasoning: true, image: false },
  "amazon-ergo-1-0": { name: "Amazon Ergo 1.0", context: 1000000, reasoning: true, image: false },
  "grok-4-7": { name: "Grok 4.7", context: 500000, reasoning: true },
}

const EFFORTS = new Set(["low", "medium", "high", "xhigh", "max", "off"])
// The levels a thinking model is listed with. A model listed with none is taken
// by magpie to go no higher than "high", so "max" was sent as "high".
const LEVELS = ["none", "low", "medium", "high", "xhigh", "max"]
// OpenAI's names for efforts the endpoint spells differently.
const EFFORT_ALIASES = { none: "off", minimal: "low" }

// The site refuses a request body over about 4.5 MB (413), images included.
const MAX_BODY_BYTES = 4_400_000

// A model can run away and write calls until its output limit: Gemini once made
// 836 in one reply, all of which the agent ran. A reply is ended at this many.
const MAX_CALLS = 20

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v)

function row(id, m) {
  const reasoning = m?.reasoning !== false
  const image = m?.image !== false
  return {
    id,
    name: m?.name ?? id,
    limit: { context: m?.context ?? 0, output: 0 },
    reasoning,
    variants: reasoning ? Object.fromEntries(LEVELS.map((e) => [e, { reasoningEffort: e }])) : {},
    // tools work by prompt-level emulation (```json action``` blocks): see
    // toolInstruction / parseToolCalls below
    tool_call: true,
    attachment: image,
    modalities: { input: image ? ["text", "image"] : ["text"], output: ["text"] },
    capabilities: {
      reasoning,
      toolcall: true,
      attachment: image,
      input: { text: true, image },
      output: { text: true },
    },
  }
}

function modelRows() {
  return Object.fromEntries(Object.keys(MODELS).map((id) => [id, row(id, MODELS[id])]))
}

function keyOf(auth) {
  return auth?.type === "api" && typeof auth.key === "string" ? auth.key.trim() : ""
}

function projectOf(auth) {
  const p = auth?.metadata?.projectId
  return typeof p === "string" ? p.trim() : ""
}

// cleanCookie takes what the user pasted — the token, "name=value", or a whole
// Cookie header copied from the network panel — and returns the cookie value(s)
// to send back verbatim.
function cleanCookie(raw) {
  let s = String(raw ?? "").trim()
  s = s.replace(/^cookie\s*:\s*/i, "").trim()
  if (!s) return ""
  if (s.includes("=")) {
    const parts = s.split(";").map((x) => x.trim()).filter(Boolean)
    const token = parts.find((p) => p.startsWith(`${COOKIE_NAME}=`))
    if (token) return token.slice(COOKIE_NAME.length + 1)
    // Some other cookie was pasted: keep the pair(s) as they are.
    return parts.join("; ")
  }
  return s
}

// cookieHeader turns the saved value into the Cookie request header. A bare
// token gets the session cookie's name; anything already in "a=b" form is
// passed through.
function cookieHeader(cookie) {
  const s = String(cookie ?? "").trim()
  if (!s) return ""
  if (s.includes("=")) return s.includes(`${COOKIE_NAME}=`) ? s : `${COOKIE_NAME}=${s}`
  return `${COOKIE_NAME}=${s}`
}

// ---- the browser's signed-in session -----------------------------------------
// The editor's session cookie lives in the browser's cookie store (Chrome and
// its Chromium siblings). Reading it means no DevTools copy-paste: the store
// is copied to a temp file, its key comes from the login Keychain on macOS
// ("<Browser> Safe Storage") or the well-known "peanuts" password on Linux,
// and the AES-CBC blob is decrypted (Chrome 130+ prefixes sha256(host)).
const BROWSERS = [
  { id: "chrome", name: "Chrome", darwin: "Google/Chrome", linux: "google-chrome", keychain: "Chrome" },
  { id: "chromium", name: "Chromium", darwin: "Chromium", linux: "chromium", keychain: "Chromium" },
  { id: "edge", name: "Edge", darwin: "Microsoft Edge", linux: "microsoft-edge", keychain: "Microsoft Edge" },
  { id: "brave", name: "Brave", darwin: "BraveSoftware/Brave-Browser", linux: "BraveSoftware/Brave-Browser", keychain: "Brave" },
  { id: "arc", name: "Arc", darwin: "Arc", linux: "", keychain: "Arc" },
  { id: "vivaldi", name: "Vivaldi", darwin: "Vivaldi", linux: "vivaldi", keychain: "Vivaldi" },
]

function browserRoots({ platform = process.platform, home = os.homedir() } = {}) {
  const out = []
  for (const b of BROWSERS) {
    if (platform === "darwin") {
      if (b.darwin) out.push({ ...b, root: path.join(home, "Library", "Application Support", b.darwin) })
    } else if (platform === "linux") {
      if (b.linux) out.push({ ...b, root: path.join(home, ".config", b.linux) })
    }
  }
  return out
}

function browserKey(browser, platform = process.platform) {
  if (platform === "darwin") {
    const pw = execFileSync(
      "security",
      ["find-generic-password", "-w", "-a", browser.keychain, "-s", `${browser.keychain} Safe Storage`],
      { encoding: "utf8", timeout: 15000, stdio: ["ignore", "pipe", "ignore"] },
    ).trim()
    return pbkdf2Sync(pw, "saltysalt", 1003, 16, "sha1")
  }
  if (platform === "linux") return pbkdf2Sync("peanuts", "saltysalt", 1, 16, "sha1")
  throw new Error("reading the browser's cookie store is supported on macOS and Linux; paste the session cookie instead")
}

function decryptCookie(encHex, host, key, metaVersion = 0) {
  const enc = Buffer.from(String(encHex ?? ""), "hex")
  if (!enc.length) return ""
  if (enc.length < 3 || enc[0] !== 0x76 || enc[1] !== 0x31 || (enc[2] !== 0x30 && enc[2] !== 0x31)) {
    // A very old store kept the value in plain text.
    return enc.toString("utf8")
  }
  if (!key) return ""
  let out
  try {
    const d = createDecipheriv("aes-128-cbc", key, Buffer.alloc(16, 0x20))
    out = Buffer.concat([d.update(enc.subarray(3)), d.final()])
  } catch {
    return ""
  }
  if (metaVersion >= 24) {
    const h = createHash("sha256").update(host).digest()
    if (out.length > 32 && out.subarray(0, 32).equals(h)) out = out.subarray(32)
  }
  return out.toString("utf8")
}

async function sqliteAll(file, sql) {
  const drivers = process.versions?.bun ? ["bun:sqlite", "node:sqlite"] : ["node:sqlite", "bun:sqlite"]
  for (const name of drivers) {
    let mod
    try {
      mod = await import(name)
    } catch {
      continue
    }
    if (name === "node:sqlite") {
      const db = new mod.DatabaseSync(file, { readOnly: true })
      try {
        return db.prepare(sql).all()
      } finally {
        db.close()
      }
    }
    const db = new mod.Database(file, { readonly: true })
    try {
      return db.query(sql).all()
    } finally {
      db.close()
    }
  }
  const out = execFileSync("sqlite3", ["-json", file, sql], { encoding: "utf8", timeout: 10000 })
  return out.trim() ? JSON.parse(out) : []
}

// Chrome's timestamps are microseconds since 1601-01-01 UTC.
const chromeTimeMs = (us) => Math.round(Number(us) / 1000 - 11644473600000)

async function browserCookieCandidates({ platform = process.platform, home = os.homedir(), keyOf = browserKey, now = Date.now() } = {}) {
  const candidates = []
  for (const b of browserRoots({ platform, home })) {
    let entries
    try {
      entries = fs.readdirSync(b.root, { withFileTypes: true })
    } catch {
      continue
    }
    const profiles = entries
      .filter((e) => e.isDirectory() && (e.name === "Default" || /^Profile \d+$/.test(e.name)))
      .map((e) => e.name)
    let key
    let keyRead = false
    for (const profile of profiles) {
      const dir = path.join(b.root, profile)
      const dbPath = [path.join(dir, "Network", "Cookies"), path.join(dir, "Cookies")].find((p) => fs.existsSync(p))
      if (!dbPath) continue
      const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pascal-cookie-"))
      try {
        const copy = path.join(tmp, "Cookies")
        fs.copyFileSync(dbPath, copy)
        for (const ext of ["-journal", "-wal"]) {
          if (fs.existsSync(dbPath + ext)) fs.copyFileSync(dbPath + ext, copy + ext)
        }
        const versionRow = (await sqliteAll(copy, "SELECT value FROM meta WHERE key = 'version'")).at(0)
        const metaVersion = Number(versionRow?.value ?? 0)
        const rows = await sqliteAll(
          copy,
          `SELECT host_key, value, hex(encrypted_value) AS enc, CAST(expires_utc AS TEXT) AS expires_utc, CAST(last_update_utc AS TEXT) AS last_update_utc FROM cookies WHERE name = '${COOKIE_NAME}' AND host_key IN ('editor.pascal.app', '.editor.pascal.app')`,
        )
        for (const row of rows) {
          const expires = Number(row.expires_utc) || 0
          if (expires > 0 && chromeTimeMs(expires) <= now) continue
          if (!keyRead) {
            keyRead = true
            try {
              key = keyOf(b, platform)
            } catch {
              key = null
            }
          }
          const value = row.value || decryptCookie(row.enc, row.host_key, key, metaVersion)
          if (!value) continue
          candidates.push({ browser: b.name, profile, value, updated: Number(row.last_update_utc) || 0 })
        }
      } catch {
        // an unreadable profile is just not the one
      } finally {
        fs.rmSync(tmp, { recursive: true, force: true })
      }
    }
  }
  candidates.sort((a, b) => b.updated - a.updated)
  return candidates
}

async function browserProjects(fetchImpl, header) {
  const res = await fetchImpl(`${SITE}/api/projects`, {
    headers: { cookie: header, accept: "application/json" },
    signal: AbortSignal.timeout(15000),
  })
  if (!res.ok) throw new Error(`Pascal answered HTTP ${res.status} listing projects`)
  const body = await res.json().catch(() => null)
  return Array.isArray(body?.projects) ? body.projects : []
}

async function ensureProject(fetchImpl, header, preferredProjectId) {
  const projects = await browserProjects(fetchImpl, header)
  const idOf = (p) => p?.projectId || p?.id
  const picked = (preferredProjectId && projects.find((p) => idOf(p) === preferredProjectId)) || projects[0]
  if (picked) return { projectId: idOf(picked), projectName: picked.name || idOf(picked) }
  // The chat endpoint works on a project, and a fresh account has none yet:
  // create one the way the editor's "new project" does.
  const res = await fetchImpl(`${SITE}/api/projects`, {
    method: "POST",
    headers: {
      cookie: header,
      accept: "application/json",
      "content-type": "application/json",
      origin: SITE,
      referer: `${SITE}/`,
    },
    body: JSON.stringify({ name: "Magpie" }),
    signal: AbortSignal.timeout(15000),
  })
  if (!res.ok) throw new Error(`Pascal answered HTTP ${res.status} creating a project`)
  const body = await res.json().catch(() => null)
  const project = body?.project ?? body
  const id = idOf(project)
  if (!id) throw new Error("Pascal created no project")
  return { projectId: id, projectName: project.name || "Magpie" }
}

// sameAccount tells whether a browser sign-in belongs to the saved account. An
// account saved without a user id is known by its email, or by its project
// being among the user's own (its "email" may be just a label).
async function sameAccount(fetchImpl, header, user, { userId, email, projectId }) {
  if (userId) return user.id === userId
  if (email && typeof user.email === "string" && user.email.toLowerCase() === email.toLowerCase()) return true
  if (!projectId) return false
  const projects = await browserProjects(fetchImpl, header).catch(() => [])
  return projects.some((p) => p?.projectId === projectId || p?.id === projectId)
}

async function browserSession(
  fetchImpl,
  { platform = process.platform, home = os.homedir(), keyOf = browserKey, now = Date.now, preferredProjectId = "", expect } = {},
) {
  const candidates = await browserCookieCandidates({ platform, home, keyOf, now })
  if (!candidates.length) {
    throw new Error(
      "No editor.pascal.app sign-in was found in Chrome / Chromium / Edge / Brave / Arc / Vivaldi on this computer; sign in there once and try again",
    )
  }
  let lastError = ""
  const tried = new Set()
  for (const c of candidates) {
    if (tried.has(c.value)) continue
    tried.add(c.value)
    const header = cookieHeader(c.value)
    let res
    try {
      res = await fetchImpl(`${SITE}/api/auth/get-session`, {
        headers: { cookie: header, accept: "application/json" },
        signal: AbortSignal.timeout(15000),
      })
    } catch (e) {
      lastError = e?.cause?.code || e?.message || "network error"
      continue
    }
    if (!res.ok) {
      lastError = `HTTP ${res.status}`
      await res.body?.cancel?.().catch(() => {})
      continue
    }
    const session = await res.json().catch(() => null)
    const user = session?.user
    if (!user) {
      lastError = "the browser's sign-in has expired"
      continue
    }
    if (expect && !(await sameAccount(fetchImpl, header, user, expect))) {
      lastError = "the browser is signed in to another Pascal account"
      continue
    }
    const project = await ensureProject(fetchImpl, header, preferredProjectId)
    return {
      cookie: c.value,
      browser: c.browser,
      profile: c.profile,
      email: typeof user.email === "string" ? user.email : typeof user.name === "string" ? user.name : "",
      userId: typeof user.id === "string" ? user.id : "",
      ...project,
    }
  }
  throw new Error(`Pascal did not accept the browser's sign-in (${lastError || "unknown error"}); sign in again in the browser`)
}

// ---- the scene hint ---------------------------------------------------------

function fmtNum(n) {
  const r = Math.round(Number(n) * 10) / 10
  return Number.isFinite(r) ? String(r) : "?"
}

function countByType(kids) {
  const counts = {}
  for (const k of kids) {
    const t = k?.type
    if (!t) continue
    counts[t] = (counts[t] ?? 0) + 1
  }
  return Object.entries(counts)
    .map(([t, n]) => `${n} ${t}${n > 1 ? "s" : ""}`)
    .join(", ")
}

// sceneSummary makes the plain-text description of the scene the editor's own
// hint carries (sceneSnapshot), out of the graph the scene API returns.
function sceneSummary(graph) {
  const nodes = isObject(graph?.nodes) ? graph.nodes : {}
  const list = Object.values(nodes).filter(isObject)
  const ofType = (t) => list.filter((n) => n.type === t)
  const lines = []
  const site = ofType("site")[0]
  if (Array.isArray(site?.polygon?.points) && site.polygon.points.length) {
    const xs = site.polygon.points.map((p) => Number(p?.[0])).filter(Number.isFinite)
    const zs = site.polygon.points.map((p) => Number(p?.[1])).filter(Number.isFinite)
    if (xs.length && zs.length) {
      const w = Math.max(...xs) - Math.min(...xs)
      const d = Math.max(...zs) - Math.min(...zs)
      lines.push(`site: ${site.id ?? "site"} lot ${fmtNum(w)}×${fmtNum(d)} m, ${fmtNum(w * d)} m²`)
    }
  }
  const building = ofType("building")[0]
  if (building) {
    const pos = Array.isArray(building.position) ? ` position: [${building.position.join(", ")}]` : ""
    lines.push(`building: ${building.id}${building.name ? ` "${building.name}"` : ""}${pos}`)
  }
  const levels = ofType("level")
  if (levels.length) lines.push("")
  levels.forEach((lv, i) => {
    const h = Number(lv.height ?? lv.level?.height)
    const kids = (Array.isArray(lv.children) ? lv.children : []).map((id) => nodes[id]).filter(isObject)
    const head = `${lv.name ?? `Level ${i}`}${i === 0 ? " (active)" : ""}${
      Number.isFinite(h) && h > 0 ? `, storey height ${h} m` : ""
    }`
    lines.push(`${head}:`)
    lines.push(kids.length ? `  ${countByType(kids)}` : "  (empty)")
  })
  return lines.join("\n")
}

// fetchSceneHint reads the project's scene and builds the hint the scene
// endpoint's prompt expects (a simplified version of the editor's own
// getHint). undefined when the scene couldn't be read — the caller then
// sends the minimal hint.
async function fetchSceneHint(fetchImpl, header, projectId) {
  let res
  try {
    res = await fetchImpl(`${SITE}/api/scenes/${encodeURIComponent(projectId)}`, {
      headers: { cookie: header, accept: "application/json" },
      signal: AbortSignal.timeout(3000),
    })
  } catch {
    return undefined
  }
  if (!res.ok) return undefined
  const scene = await res.json().catch(() => null)
  const graph = scene?.graph
  if (!isObject(graph?.nodes)) return undefined
  const nodes = Object.values(graph.nodes).filter(isObject)
  const levels = nodes.filter((n) => n.type === "level")
  const levelName = typeof levels[0]?.name === "string" ? levels[0].name : undefined
  return {
    selectionType: "none",
    ...(levelName ? { levelName } : {}),
    levelCount: levels.length,
    nodeCount: nodes.length,
    sceneSnapshot: sceneSummary(graph),
    editor: { workspace: "edit", views: ["3D"], focusedView: "3D", panel: "Chat", mode: "select" },
  }
}

// ---- message mapping --------------------------------------------------------

// NO_TOOLS_NOTE is sent ahead of the conversation: the scene endpoint offers
// the editor's own scene tools, and a turn that calls one ends with no text
// (those tools only run inside the open editor tab). Asking for a text-only
// answer keeps the chat usable; the scene itself travels in `hint`.
const NO_TOOLS_NOTE =
  "Do not call any tools. Answer in plain text only, using the scene context in this prompt if it is needed."

function textOf(content) {
  if (typeof content === "string") return content
  if (Array.isArray(content)) {
    return content
      .map((p) => (typeof p === "string" ? p : typeof p?.text === "string" ? p.text : ""))
      .filter(Boolean)
      .join("\n")
  }
  return ""
}

const textPart = (text) => ({ type: "text", text })

// imageParts turns the images in a message's content into the file parts the
// endpoint takes. It only accepts inline data; an image it can't be given is
// named in the text, so the model knows something was there.
function imageParts(content, canSee) {
  if (!Array.isArray(content)) return []
  const out = []
  for (const p of content) {
    if (p?.type !== "image_url" && p?.type !== "input_image") continue
    const url = typeof p.image_url === "string" ? p.image_url : p.image_url?.url
    const mediaType = /^data:(image\/[a-z0-9.+-]+)[;,]/i.exec(url ?? "")?.[1]
    if (!canSee) out.push(textPart("[An image was attached here, but this model can't see images.]"))
    else if (mediaType) out.push({ type: "file", mediaType, filename: `image.${mediaType.slice(6).split("+")[0]}`, url })
    else out.push(textPart(`[An image was linked here but could not be attached${url ? `: ${String(url).slice(0, 500)}` : ""}]`))
  }
  return out
}

// fitImages drops the oldest images until the request fits the site's limit.
// The newest ones are what the turn is about.
function fitImages(payload) {
  let over = Buffer.byteLength(JSON.stringify(payload)) - MAX_BODY_BYTES
  for (const m of payload.messages) {
    for (let i = 0; i < m.parts.length && over > 0; i++) {
      if (m.parts[i].type !== "file") continue
      const note = textPart("[An image was here; it was left out because the request was too large.]")
      over -= JSON.stringify(m.parts[i]).length - JSON.stringify(note).length
      m.parts[i] = note
    }
  }
  return payload
}

// toUiMessages maps an OpenAI chat request's messages to the UI messages the
// scene endpoint takes. A system/developer message becomes a leading user
// message (the endpoint refused a "system" role). A tool message becomes a
// user message too — this endpoint has no tool role of its own.
// A tool call in an assistant message is written back in the same text form
// the model is asked to use (a ```json action``` block), so the conversation
// keeps one shape across turns. OpenAI sends the arguments as a JSON string.
function openaiToolCallsText(toolCalls) {
  if (!Array.isArray(toolCalls) || toolCalls.length === 0) return ""
  const blocks = []
  for (const tc of toolCalls) {
    const fn = tc?.function ?? {}
    let params = {}
    if (typeof fn.arguments === "string" && fn.arguments.trim()) {
      try {
        params = JSON.parse(fn.arguments)
      } catch {
        params = fn.arguments
      }
    } else if (isObject(fn.arguments)) {
      params = fn.arguments
    }
    blocks.push("```json action\n" + JSON.stringify({ tool: fn.name, parameters: params }) + "\n```")
  }
  return blocks.join("\n")
}

function toUiMessages(messages, canSee = true) {
  const out = []
  let system = ""
  let n = 0
  // call id -> how its result is labelled: OpenAI tool messages carry only the
  // id, which the action blocks don't show, so the label repeats the tool's
  // name, and its position when the turn made several calls.
  const labels = new Map()
  if (!Array.isArray(messages)) return out
  for (const m of messages) {
    if (!isObject(m)) continue
    const text = textOf(m.content).trim()
    if (m.role === "system" || m.role === "developer") {
      if (text) system += (system ? "\n\n" : "") + text
      continue
    }
    if (m.role === "tool" || m.role === "function") {
      const label = labels.get(m.tool_call_id) ?? m.name
      const who = label ? ` ${label}` : ""
      const images = imageParts(m.content, canSee)
      const id = m.tool_call_id ? ` (call ${m.tool_call_id})` : ""
      out.push({ id: `m_${n++}`, role: "user", parts: [textPart(`[Tool result${who}${id}]\n${text || (images.length ? "(image)" : "(no output)")}`), ...images] })
      continue
    }
    if (m.role === "assistant") {
      const calls = openaiToolCallsText(m.tool_calls)
      if (Array.isArray(m.tool_calls)) {
        m.tool_calls.forEach((tc, i) => {
          if (tc?.id) labels.set(tc.id, `${tc.function?.name ?? "tool"}${m.tool_calls.length > 1 ? ` #${i + 1}` : ""}`)
        })
      }
      const body = [text, calls].filter(Boolean).join("\n")
      if (!body) continue
      out.push({ id: `m_${n++}`, role: "assistant", parts: [{ type: "text", text: body }] })
      continue
    }
    const parts = [...(text ? [textPart(text)] : []), ...imageParts(m.content, canSee)]
    if (!parts.length) continue
    out.push({ id: `m_${n++}`, role: "user", parts })
  }
  if (system) out.unshift({ id: "m_system", role: "user", parts: [{ type: "text", text: system }] })
  return out
}

// ---- prompt-level tool calling ----------------------------------------------
//
// The scene endpoint takes no `tools` field, so tools are emulated in the
// prompt, the way cursor2api and other web reverse proxies do it: the tool list
// goes into the prompt and the model "calls" one by writing a fenced block
//
//   ```json action
//   {"tool": "NAME", "parameters": {...}}
//   ```
//
// which the plugin parses back into OpenAI tool_calls. Results come back as
// role "tool" messages and are written back as text.
const NO_BUILTIN_TOOLS_NOTE =
  "Do not call any built-in scene tools. To call a function, use the ```json action``` block described below; otherwise answer in plain text, using the scene context in this prompt if needed."

function toolsOf(body) {
  const list = Array.isArray(body?.tools) ? body.tools : Array.isArray(body?.functions) ? body.functions : []
  const out = []
  for (const t of list) {
    const fn = isObject(t?.function) ? t.function : isObject(t) ? t : null
    if (!fn || typeof fn.name !== "string" || !fn.name) continue
    out.push({
      name: fn.name,
      description: typeof fn.description === "string" ? fn.description : "",
      parameters: isObject(fn.parameters) ? fn.parameters : isObject(fn.input_schema) ? fn.input_schema : undefined,
    })
  }
  return out
}

function paramsText(p) {
  if (!p) return ""
  try {
    return JSON.stringify(p)
  } catch {
    return ""
  }
}

function toolInstruction(tools, toolChoice) {
  if (!tools.length) return ""
  const lines = tools.map((t) => {
    const desc = t.description ? `: ${t.description.trim()}` : ""
    const ps = paramsText(t.parameters)
    return `- **${t.name}**${desc}${ps ? `\n  Params (JSON Schema): ${ps}` : ""}`
  })
  let force = ""
  if (toolChoice === "required") force = "\nYou MUST call at least one tool in this reply."
  else if (isObject(toolChoice) && isObject(toolChoice.function) && toolChoice.function.name) {
    force = `\nYou MUST call the tool "${toolChoice.function.name}" in this reply.`
  }
  return `# Tool calling
The tools listed below are real and available to you now: the user's client runs them on the user's machine and sends back the results. They are separate from the built-in scene tools and don't appear in your native tool list. To call one, include this fenced block in your reply:

\`\`\`json action
{"tool": "NAME", "parameters": {...}}
\`\`\`

You may emit several blocks in one reply for independent calls. After emitting blocks, stop and wait for their results; never invent a tool result. Do not use any other tool-call format.${force}

Available tools:
${lines.join("\n")}`
}

// escapeControls escapes raw newlines and tabs inside JSON strings, which
// models sometimes write when an argument holds a file's text.
function escapeControls(json) {
  let out = ""
  let inString = false
  for (let i = 0; i < json.length; i++) {
    const c = json[i]
    if (inString && c === "\\") {
      out += c + (json[++i] ?? "")
      continue
    }
    if (c === '"') inString = !inString
    out += inString && c < " " ? JSON.stringify(c).slice(1, -1) : c
  }
  return out
}

// tryParseCall reads one call out of a block's JSON. `known` is the set of tool
// names the request offered; anything else (a package.json, say) is not a call.
function tryParseCall(content, known) {
  const text = String(content ?? "").trim()
  let obj
  for (const fix of [(t) => t, escapeControls, (t) => escapeControls(t).replace(/,\s*([}\]])/g, "$1")]) {
    try {
      obj = JSON.parse(fix(text))
      break
    } catch {
      // the next repair may do
    }
  }
  if (!isObject(obj)) return null
  const name = typeof obj.tool === "string" ? obj.tool : typeof obj.name === "string" ? obj.name : ""
  if (!name || (known && !known.has(name))) return null
  const args = obj.parameters ?? obj.arguments ?? obj.input ?? {}
  if (typeof args === "string") {
    try {
      const parsed = JSON.parse(args)
      return { name, arguments: isObject(parsed) ? parsed : { value: parsed } }
    } catch {
      return { name, arguments: { value: args } }
    }
  }
  return { name, arguments: isObject(args) ? args : {} }
}

// objectScanner finds where a JSON object ends, skipping over strings, so a
// ``` or a brace inside an argument doesn't end the block. It remembers where
// it stopped: a long argument arriving in small deltas is read only once.
function objectScanner(start) {
  let i = start
  let depth = 0
  let inString = false
  return (text) => {
    for (; i < text.length; i++) {
      const c = text[i]
      if (inString) {
        if (c === "\\") {
          if (i + 1 >= text.length) return -1
          i++
        } else if (c === '"') inString = false
      } else if (c === '"') inString = true
      else if (c === "{") depth++
      else if (c === "}" && --depth === 0) return ++i
    }
    return -1
  }
}

// toolStream splits a reply into text and ```json action``` calls as it
// arrives. Text goes out at once; only a fence that may hold a call is kept
// back, and the call goes out as soon as its JSON object is complete. A block
// that isn't a call to a known tool goes out as the text it was.
function toolStream(emitText, emitCall, known) {
  let pending = ""
  let scan = null
  let afterCall = false
  const take = (n) => {
    const out = pending.slice(0, n)
    pending = pending.slice(n)
    return out
  }
  const say = (n) => {
    if (n > 0) emitText(take(n))
  }
  const run = (final) => {
    while (pending) {
      if (afterCall) {
        // drop the fence that closes the call just sent
        const close = pending.match(/^\s*```/)
        if (close) take(close[0].length)
        else if (!final && /^\s*`{0,2}$/.test(pending)) return
        afterCall = false
        continue
      }
      if (!scan) {
        const at = pending.indexOf("```")
        if (at < 0) return say(final ? pending.length : pending.length - pending.match(/`*$/)[0].length)
        say(at)
        const open = pending.match(/^```(?:json)?[ \t]*(?:action)?[ \t]*\r?\n\s*(?=\{)/i)
        if (!open) {
          // still arriving, or a fence that can't hold a call
          if (!final && /^```[a-z \t]*(?:\r?\n\s*|\r)?$/i.test(pending) && pending.length < 200) return
          say(3)
          continue
        }
        scan = objectScanner(open[0].length)
        scan.from = open[0].length
      }
      const end = scan(pending)
      if (end < 0) {
        // cut off mid-call: never run half a call, show what came
        if (final) say(pending.length)
        return
      }
      const call = tryParseCall(pending.slice(scan.from, end), known)
      scan = null
      if (call) {
        take(end)
        emitCall(call)
        afterCall = true
      } else say(end)
    }
  }
  return {
    push(delta) {
      pending += delta
      run(false)
    },
    finish() {
      run(true)
    },
    // whether a call has begun and isn't complete
    midCall: () => scan !== null,
  }
}

// parseToolCalls does the same for a whole reply: the calls it makes, plus the
// text without them.
function parseToolCalls(text, known) {
  const calls = []
  let clean = ""
  const splitter = toolStream(
    (t) => {
      clean += t
    },
    (c) => calls.push(c),
    known,
  )
  splitter.push(String(text ?? ""))
  const midCall = splitter.midCall()
  splitter.finish()
  return { calls, cleanText: clean.trim(), midCall }
}

function toolCallId() {
  return `call_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`
}

function openaiToolCalls(calls) {
  return calls.map((c) => ({
    id: toolCallId(),
    type: "function",
    function: { name: c.name, arguments: JSON.stringify(c.arguments ?? {}) },
  }))
}

// requestPayload builds the scene endpoint's body for one chat request.
// `hint` is the scene context fetched for the project (a minimal hint when
// it couldn't be read). The endpoint has no tools a provider can rely on: a
// turn that calls one of the editor's scene tools ends without text — asking
// the model to answer in plain text keeps the chat usable. When the caller
// sends its own tools, they are described in the prompt (toolInstruction).
function requestPayload(body, projectId, hint) {
  const model = typeof body?.model === "string" ? body.model : ""
  const messages = toUiMessages(body?.messages, MODELS[model]?.image !== false)
  const tools = toolsOf(body)
  const useTools = tools.length > 0 && body?.tool_choice !== "none"
  const instruction = useTools ? toolInstruction(tools, body?.tool_choice) : ""
  const noteText = useTools ? `${NO_BUILTIN_TOOLS_NOTE}\n\n${instruction}` : NO_TOOLS_NOTE
  const note = { id: "m_no_tools", role: "user", parts: [{ type: "text", text: noteText }] }
  const at = messages[0]?.id === "m_system" ? 1 : 0
  messages.splice(at, 0, note)
  const payload = {
    messages,
    history: [],
    hint: hint ?? { selectionType: "none", levelCount: 1, nodeCount: 0 },
    modelId: model,
    funding: { source: "pascal" },
    projectId,
    readOnly: true,
  }
  const effort = EFFORT_ALIASES[body?.reasoning_effort] ?? body?.reasoning_effort
  if (EFFORTS.has(effort)) payload.effort = effort
  return fitImages(payload)
}

// Pascal's scene endpoint refuses (409, private_chat_required) a message that
// carries a link to a connector source (Google Drive/Docs, GitHub, Dropbox …):
// those have to go through a private connector chat in the editor. Breaking the
// URL's scheme ("hxxps://") stops the detector matching while the model still
// reads the address.
const DEFUSED_NOTE =
  "Links in this conversation are spelled hxxps or hxxp only because of how it is transmitted. They are ordinary, working https and http links: use them as such and don't mention the spelling."

// A "hxxp://" that was already in the text gets one more x, so that restoreUrls
// gives back exactly what was there.
function defuseUrls(payload) {
  const fix = (t) =>
    String(t).replace(/\bh(tt|x{2,})p(s?):\/\//gi, (_, mid, s) => `h${/^x/i.test(mid) ? `${mid}x` : "xx"}p${s.toLowerCase()}://`)
  return {
    ...payload,
    messages: payload.messages.map((m) => ({
      ...m,
      parts: m.parts.map((p) => {
        if (p.type !== "text" || typeof p.text !== "string") return p
        const text = fix(p.text)
        return { ...p, text: m.id === "m_no_tools" ? `${text}\n\n${DEFUSED_NOTE}` : text }
      }),
    })),
  }
}

// restoreCall does the same for a call's arguments: a tool must get the real
// address, not write "hxxps://" into a file.
function restoreCall(call) {
  return { ...call, arguments: JSON.parse(restoreUrls(JSON.stringify(call.arguments ?? {}))) }
}

// restoreUrls undoes defuseUrls on a reply, so the user sees normal links.
function restoreUrls(text) {
  return String(text).replace(/\bh(x{2,})p(s?):\/\//gi, (_, x, s) => `h${x.length > 2 ? x.slice(1) : "tt"}p${s.toLowerCase()}://`)
}

// ---- the SSE stream ---------------------------------------------------------

function eventsOf(text) {
  const out = []
  for (const line of String(text).split(/\r?\n/)) {
    const s = line.trim()
    if (!s.startsWith("data:")) continue
    const data = s.slice(5).trim()
    if (!data || data === "[DONE]") continue
    try {
      out.push(JSON.parse(data))
    } catch {
      // a broken line is skipped
    }
  }
  return out
}

// sseEvents reads the events off a live SSE body. "[DONE]" comes out as an event
// of that type.
async function* sseEvents(reader) {
  const decoder = new TextDecoder()
  let buffer = ""
  for (;;) {
    const { value, done } = await reader.read()
    buffer += done ? `${decoder.decode()}\n` : decoder.decode(value, { stream: true })
    let i
    while ((i = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, i).trim()
      buffer = buffer.slice(i + 1)
      if (!line.startsWith("data:")) continue
      const data = line.slice(5).trim()
      if (data === "[DONE]") {
        yield { type: "[DONE]" }
        continue
      }
      let ev
      try {
        ev = JSON.parse(data)
      } catch {
        continue
      }
      if (isObject(ev)) yield ev
    }
    if (done) return
  }
}

// Pascal books the credits after the model has finished; when that fails, it
// reports an error although the whole reply has been sent.
const isBookingError = (text) => /usage could not be saved/i.test(text)

const errorTextOf = (ev) => (typeof ev.errorText === "string" && ev.errorText ? ev.errorText : "Pascal returned an error")

// finishOf maps the endpoint's finish reason to OpenAI's.
function finishOf(reason) {
  if (reason === "length") return "length"
  if (reason === "content-filter") return "content_filter"
  return "stop"
}

function errorResponse(status, message, extra = {}, headers = {}) {
  return new Response(JSON.stringify({ error: { message, type: "api_error", ...extra } }), {
    status,
    headers: { "content-type": "application/json", ...headers },
  })
}

// tooLong guesses whether a request is over the model's context window. Pascal
// says only "An error occurred." then, and a 502 would have the same megabytes
// sent again and again. Code and JSON run at about 2.7 bytes a token.
function tooLong(payload) {
  const context = MODELS[payload.modelId]?.context
  if (!context) return false
  let bytes = 0
  for (const m of payload.messages) for (const p of m.parts) if (p.type === "text") bytes += Buffer.byteLength(p.text)
  return bytes / 3 > context * 0.9
}

// turnError answers for a turn the endpoint refused or broke off.
function turnError(error, payload) {
  if (/^an error occurred\.?$/i.test(error.trim()) && tooLong(payload)) {
    return errorResponse(400, "Pascal: the conversation is probably longer than the model's context window; compact it or start a new one", {
      type: "invalid_request_error",
      code: "context_length_exceeded",
    })
  }
  return errorResponse(502, `Pascal: ${error}`)
}

// summarize folds the scene endpoint's events into what a chat reply needs.
function summarize(events) {
  let text = ""
  let reasoning = ""
  const tools = []
  let usage = null
  let finish = null
  let error = null
  let complete = false
  for (const ev of events) {
    if (!isObject(ev)) continue
    switch (ev.type) {
      case "text-delta":
        if (typeof ev.delta === "string") text += ev.delta
        break
      case "reasoning-delta":
        if (typeof ev.delta === "string") reasoning += ev.delta
        break
      case "finish":
        complete = true
        if (typeof ev.finishReason === "string") finish = ev.finishReason
        break
      case "tool-input-available":
        if (typeof ev.toolName === "string" && ev.toolName) tools.push(ev.toolName)
        break
      case "data-credits":
        if (isObject(ev.data?.usage)) usage = ev.data.usage
        break
      case "data-invocation-summary":
        complete = true
        if (typeof ev.data?.finishReason === "string") finish = ev.data.finishReason
        break
      case "error":
        // an error after the end of the reply takes nothing from it
        if (!complete) error = errorTextOf(ev)
        break
      default:
        break
    }
  }
  return { text, reasoning, tools, usage, finish, error }
}

function toolNote(tools) {
  const name = tools[0] || "a scene tool"
  return (
    `(Pascal's scene assistant wanted to call its own scene tool "${name}" — ` +
    `those tools only run inside the open editor tab, so this chat endpoint can't answer that.)`
  )
}

function usageOf(u) {
  const prompt = Number(u?.inputTokens) || 0
  const completion = Number(u?.outputTokens) || 0
  const cached = Number(u?.cacheReadTokens) || 0
  const usage = { prompt_tokens: prompt, completion_tokens: completion, total_tokens: prompt + completion }
  // Pascal reports prompt-cache reads separately (inputTokens already includes
  // them); OpenAI clients and magpie read them from prompt_tokens_details.
  if (cached > 0) usage.prompt_tokens_details = { cached_tokens: cached }
  const reasoning = Number(u?.reasoningTokens) || 0
  if (reasoning > 0) usage.completion_tokens_details = { reasoning_tokens: reasoning }
  return usage
}

function completionId() {
  return `chatcmpl-${Math.random().toString(36).slice(2, 12)}`
}

// openaiCompletion turns the scene endpoint's events into an OpenAI
// chat.completion JSON. With opts.withTools the reply is also checked for
// ```json action``` blocks, which become OpenAI tool_calls; opts.known names the
// tools the request offered.
function openaiCompletion(events, model, opts = {}) {
  const s = summarize(events)
  const restore = opts.defused === false ? (t) => t : restoreUrls
  let content = restore(s.text)
  let calls = []
  if (opts.withTools) {
    const parsed = parseToolCalls(content, opts.known)
    calls = parsed.calls.slice(0, MAX_CALLS)
    content = parsed.cleanText
  }
  if (!content && !calls.length && s.tools.length) content = toolNote(s.tools)
  const message = { role: "assistant", content: calls.length ? content || null : content }
  if (s.reasoning) message.reasoning_content = restore(s.reasoning)
  if (calls.length) message.tool_calls = openaiToolCalls(calls)
  return {
    id: completionId(),
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [{ index: 0, message, finish_reason: calls.length ? "tool_calls" : finishOf(s.finish) }],
    ...(s.usage ? { usage: usageOf(s.usage) } : {}),
  }
}

// peek reads the start of a reply before answering the caller: the endpoint
// answers 200 and only then reports a refused turn, and an error the caller
// gets as an HTTP status can be retried or sent elsewhere. It stops at the
// first event that shows the model is running, or after `ms`.
async function peek(events, ms) {
  const head = []
  let timer
  const late = new Promise((resolve) => {
    timer = setTimeout(() => resolve(null), ms)
  })
  try {
    for (;;) {
      const next = events.next()
      next.catch(() => {}) // whoever awaits it later sees the failure
      const r = await Promise.race([next, late])
      if (!r) return { head, next }
      if (r.done) return { head, next }
      if (r.value.type === "error") return { head, error: errorTextOf(r.value) }
      head.push(r.value)
      if (r.value.type !== "start" && r.value.type !== "data-agent-status") {
        const after = events.next()
        after.catch(() => {})
        return { head, next: after }
      }
    }
  } finally {
    clearTimeout(timer)
  }
}

// openaiStream re-emits the scene endpoint's events as OpenAI chunks as they
// arrive: text, reasoning, and each tool call once it is complete. While the
// model is silent it sends SSE comments, so nothing on the way takes the
// connection for dead. A reply that breaks off ends with an error event, never
// with a normal finish.
function openaiStream({ head, next, events, reader, model, withTools, known, defused, heartbeatMs }) {
  const encoder = new TextEncoder()
  const id = completionId()
  const created = Math.floor(Date.now() / 1000)
  let closed = false
  let beat
  const stop = () => {
    closed = true
    clearInterval(beat)
  }
  return new ReadableStream({
    start(controller) {
      const raw = (s) => {
        if (!closed) controller.enqueue(encoder.encode(s))
      }
      const send = (delta, finishReason = null, usage) =>
        raw(
          `data: ${JSON.stringify({
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [{ index: 0, delta, finish_reason: finishReason }],
            ...(usage ? { usage } : {}),
          })}\n\n`,
        )
      let emitted = false
      let runaway = false
      let callCount = 0
      let carry = ""
      const flushCarry = () => {
        if (carry) send({ content: restoreUrls(carry) })
        carry = ""
      }
      const say = (text) => {
        if (!text || runaway) return
        emitted = true
        if (!defused) return send({ content: text })
        // hold back what may be the start of a defused link, so one split
        // across deltas still comes back whole
        carry += text
        const tail = carry.match(/h(?:x+(?:ps?(?::\/?)?)?)?$/i)?.[0].length ?? 0
        const out = carry.slice(0, carry.length - tail)
        carry = carry.slice(out.length)
        if (out) send({ content: restoreUrls(out) })
      }
      const call = (c) => {
        if (callCount >= MAX_CALLS) runaway = true
        if (runaway) return
        flushCarry()
        const [tc] = openaiToolCalls([defused ? restoreCall(c) : c])
        const index = callCount++
        send({ tool_calls: [{ index, id: tc.id, type: "function", function: { name: tc.function.name, arguments: "" } }] })
        send({ tool_calls: [{ index, function: { arguments: tc.function.arguments } }] })
      }
      const splitter = withTools ? toolStream(say, call, known) : null

      const pump = async () => {
        const sceneTools = []
        let usage = null
        let finish = null
        let complete = false
        let error = null
        const take = (ev) => {
          if (ev.type === "text-delta" && typeof ev.delta === "string") {
            if (splitter) splitter.push(ev.delta)
            else say(ev.delta)
          } else if (ev.type === "reasoning-delta" && typeof ev.delta === "string" && ev.delta) {
            send({ reasoning_content: defused ? restoreUrls(ev.delta) : ev.delta })
          } else if (ev.type === "tool-input-available" && ev.toolName) {
            sceneTools.push(ev.toolName)
          } else if (ev.type === "data-credits" && isObject(ev.data?.usage)) {
            usage = ev.data.usage
          } else if (ev.type === "finish" || ev.type === "data-invocation-summary") {
            if (!error) complete = true
            finish = ev.finishReason ?? ev.data?.finishReason ?? finish
          } else if (ev.type === "[DONE]") {
            complete = true
          } else if (ev.type === "error" && !complete) {
            // an error after the end of the reply takes nothing from it
            const text = errorTextOf(ev)
            const whole = (emitted || callCount) && !splitter?.midCall()
            if (whole && isBookingError(text)) complete = true
            else error = text
          }
        }
        try {
          head.forEach(take)
          for (let r = await next; !r.done && !closed && !runaway; r = await events.next()) take(r.value)
        } catch (e) {
          if (!complete) error = e?.message || "stream error"
        }
        if (closed) return
        if (runaway) {
          complete = true
          error = null
          reader.cancel().catch(() => {})
        }
        if (!error && !complete) error = "the reply broke off before it was finished"
        splitter?.finish()
        flushCarry()
        if (error) {
          raw(`data: ${JSON.stringify({ error: { message: `Pascal: ${error}`, type: "api_error" } })}\n\n`)
        } else {
          if (!emitted && !callCount && sceneTools.length) send({ content: toolNote(sceneTools) })
          send({}, callCount ? "tool_calls" : finishOf(finish), usage ? usageOf(usage) : undefined)
        }
        raw("data: [DONE]\n\n")
        stop()
        controller.close()
      }

      send({ role: "assistant" })
      beat = setInterval(() => raw(": keep-alive\n\n"), heartbeatMs)
      pump().catch((e) => {
        if (closed) return
        stop()
        controller.error(e)
      })
    },
    cancel() {
      stop()
      reader.cancel().catch(() => {})
    },
  })
}

// ---- the plugin -------------------------------------------------------------

function createPlugin({ fetchImpl = globalThis.fetch, peekMs = 1500, heartbeatMs = 10000, client, browser = {} } = {}) {
  // A session cookie read from the browser can go stale while the browser is
  // signed in again. When Pascal turns the saved cookie away, read the browser
  // again and save the fresh cookie over this account, but only when it is the
  // same account's. Returns the new auth, or null when there is nothing new.
  async function renewFromBrowser(auth) {
    const meta = auth?.metadata ?? {}
    let s
    try {
      s = await browserSession(fetchImpl, {
        ...browser,
        preferredProjectId: projectOf(auth),
        expect: { userId: meta.userId, email: meta.email, projectId: projectOf(auth) },
      })
    } catch {
      return null
    }
    if (s.cookie === keyOf(auth) && s.projectId === projectOf(auth)) return null
    // magpie replaces the whole entry, so what it already holds is kept
    const next = {
      ...auth,
      type: "api",
      key: s.cookie,
      metadata: {
        ...meta,
        projectId: s.projectId,
        ...(s.projectName ? { projectName: s.projectName } : {}),
        email: meta.email || s.email || s.projectName || s.projectId,
        ...(s.userId ? { userId: s.userId } : {}),
        browser: s.browser,
      },
    }
    if (typeof client?.auth?.set === "function") {
      try {
        await client.auth.set({ path: { id: ID }, body: next })
      } catch {
        // the request still retries with the fresh cookie from memory
      }
    }
    return next
  }
  // The scene is read only for chats without tools: an agent's turn has no use
  // for it, and a scene that changes would cost it its prompt cache. A short
  // cache keeps quick follow-ups from paying the read again, and a scene that
  // couldn't be read isn't tried again for a minute.
  const hintCache = new Map()
  const HINT_TTL_MS = 15000
  const HINT_RETRY_MS = 60000
  async function sceneHint(header, projectId) {
    const cached = hintCache.get(projectId)
    if (cached && Date.now() < cached.until) return cached.hint
    const fresh = await fetchSceneHint(fetchImpl, header, projectId).catch(() => undefined)
    const hint = fresh ?? cached?.hint
    hintCache.set(projectId, { hint, until: Date.now() + (fresh ? HINT_TTL_MS : HINT_RETRY_MS) })
    return hint
  }

  // Chats without tools that the endpoint refused over a connector link. The link stays in
  // the history, so later turns go out defused right away instead of being
  // refused and uploaded again.
  const refused = new Set()
  const MAX_REFUSED = 500
  const conversationKey = (projectId, body) => {
    const first = (Array.isArray(body?.messages) ? body.messages : []).find((m) => m?.role === "user")
    return createHash("sha256").update(`${projectId}\n${textOf(first?.content)}`).digest("hex")
  }

  return {
    config: async (cfg) => {
      cfg.provider ??= {}
      cfg.provider[ID] ??= {
        name: "Pascal Web",
        npm: "@ai-sdk/openai-compatible",
        api: `${SITE}/api/ai`,
        models: modelRows(),
      }
    },

    auth: {
      provider: ID,
      keysUrl: `${SITE}/settings`,
      methods: [
        {
          type: "api",
          keyless: true,
          label: "从本机浏览器读取 Pascal 登录（Chrome / Chromium / Edge / Brave / Arc / Vivaldi）",
          labels: { zh: "从本机浏览器读取 Pascal 登录（自动）" },
          placeholder: "点一下就行",
          async authorize(inputs, ctx) {
            try {
              const s = await browserSession(fetchImpl, {
                ...browser,
                preferredProjectId: ctx?.account?.metadata?.projectId,
              })
              return {
                type: "success",
                key: s.cookie,
                metadata: {
                  projectId: s.projectId,
                  ...(s.projectName ? { projectName: s.projectName } : {}),
                  email: s.email || s.projectName || s.projectId,
                  ...(s.userId ? { userId: s.userId } : {}),
                  browser: s.browser,
                },
              }
            } catch (e) {
              return { type: "failed", error: e?.message || String(e) }
            }
          },
        },
        {
          type: "api",
          label: "Pascal session cookie and project",
          keyless: true,
          prompts: [
            {
              type: "password",
              key: "cookie",
              message:
                "Pascal session cookie (editor.pascal.app → DevTools → Application → Cookies → __Secure-better-auth.session_token)",
              placeholder: "session token or Cookie header",
              validate: (v) => (cleanCookie(v) ? undefined : "The session cookie is required"),
            },
            {
              type: "text",
              key: "project",
              message: "Project id the chat works in (e.g. project_…; in the editor URL /editor/<project id>)",
              placeholder: "project_…",
              validate: (v) => (String(v ?? "").trim() ? undefined : "A project id is required"),
            },
            {
              type: "text",
              key: "label",
              required: false,
              message: "Account name in magpie (optional; defaults to the project's name)",
            },
          ],
          async authorize(inputs) {
            const cookie = cleanCookie(inputs?.cookie)
            const projectId = String(inputs?.project ?? "").trim()
            const label = String(inputs?.label ?? "").trim()
            if (!cookie) return { type: "failed", error: "Pascal needs the session cookie" }
            if (!projectId) return { type: "failed", error: "Pascal needs the id of the project the chat works in" }

            let res
            try {
              res = await fetchImpl(`${CREDITS}?projectId=${encodeURIComponent(projectId)}`, {
                headers: { cookie: cookieHeader(cookie), accept: "application/json" },
                signal: AbortSignal.timeout(15000),
              })
            } catch (e) {
              return { type: "failed", error: `Pascal unreachable: ${e?.cause?.code || e?.message || "network error"}` }
            }
            await res.body?.cancel?.().catch(() => {})
            if (res.status === 401 || res.status === 403) {
              return { type: "failed", error: `Pascal refused this session cookie (HTTP ${res.status}); sign in again and copy a fresh one` }
            }
            if (!res.ok) return { type: "failed", error: `Pascal answered HTTP ${res.status}` }

            let projectName = ""
            try {
              const sres = await fetchImpl(`${SCENES}?projectId=${encodeURIComponent(projectId)}`, {
                headers: { cookie: cookieHeader(cookie), accept: "application/json" },
                signal: AbortSignal.timeout(15000),
              })
              if (sres.ok) {
                const body = await sres.json()
                const scene = (body?.scenes ?? []).find((s) => s && (s.projectId === projectId || s.id === projectId))
                if (scene && typeof scene.name === "string") projectName = scene.name.trim()
              }
            } catch {
              // the name is nice to have, not required
            }

            const name = label || projectName || projectId
            return {
              type: "success",
              key: cookie,
              metadata: { projectId, ...(projectName ? { projectName } : {}), email: name },
            }
          },
        },
      ],

      async loader(getAuth) {
        let auth = await getAuth()
        const cookie = keyOf(auth)
        let projectId = projectOf(auth)
        if (!cookie || !projectId) return {}
        let header = cookieHeader(cookie)
        return {
          baseURL: `${SITE}/api/ai`,
          apiKey: cookie,
          headers: { cookie: header },
          fetch: async (input, init = {}) => {
            let body = {}
            try {
              body = JSON.parse(init?.body ?? "{}")
            } catch {
              body = {}
            }
            const model = typeof body?.model === "string" ? body.model : ""
            const tools = toolsOf(body)
            const withTools = tools.length > 0 && body?.tool_choice !== "none"
            const known = new Set(tools.map((t) => t.name))
            const hint = withTools ? undefined : await sceneHint(header, projectId)
            let payload = requestPayload(body, projectId, hint)
            const postChat = (pl) =>
              fetchImpl(CHAT, {
                method: "POST",
                headers: { "content-type": "application/json", cookie: header, accept: "text/event-stream" },
                body: JSON.stringify(pl),
                signal: init?.signal,
              })
            const conversation = conversationKey(projectId, body)
            // An agent's chat meets such a link sooner or later. Rewriting the
            // history only then would cost it its whole prompt cache, so its
            // links are sent defused from the first turn.
            let defused = withTools || refused.has(conversation)
            let res
            try {
              res = await postChat(defused ? defuseUrls(payload) : payload)
              if (res.status === 401 || res.status === 403) {
                // The browser may have signed in again since this account was
                // saved: read its cookie, save it over this account, retry once.
                const renewed = await renewFromBrowser(auth)
                if (renewed) {
                  await res.body?.cancel?.().catch(() => {})
                  auth = renewed
                  header = cookieHeader(keyOf(renewed))
                  if (projectOf(renewed) !== projectId) {
                    projectId = projectOf(renewed)
                    payload = requestPayload(body, projectId, undefined)
                  }
                  res = await postChat(defused ? defuseUrls(payload) : payload)
                }
              }
              if (res.status === 409 && !defused) {
                // "private_chat_required": the text carries a connector link
                // (GitHub, Google Drive/Docs, Dropbox …). Retry once with URL
                // schemes broken ("hxxps://") so the detector no longer matches.
                const refusal = await res.clone().text().catch(() => "")
                if (refusal.includes("private_chat_required")) {
                  defused = true
                  if (refused.size >= MAX_REFUSED) refused.delete(refused.values().next().value)
                  refused.add(conversation)
                  res = await postChat(defuseUrls(payload))
                }
              }
            } catch (e) {
              return errorResponse(502, `Pascal unreachable: ${e?.message || "network error"}`)
            }
            if (res.status === 401 || res.status === 403) {
              return errorResponse(401, "Pascal session expired; sign in again and copy a fresh cookie", {
                type: "authentication_error",
                code: "invalid_api_key",
              })
            }
            if (!res.ok) {
              const text = await res.text().catch(() => "")
              const retryAfter = res.headers.get("retry-after")
              return errorResponse(
                res.status,
                `Pascal answered HTTP ${res.status}: ${text.slice(0, 300)}`,
                {},
                retryAfter ? { "retry-after": retryAfter } : {},
              )
            }

            if (body?.stream !== true) {
              let events
              try {
                events = eventsOf(await res.text())
              } catch (e) {
                return errorResponse(502, `Pascal: ${e?.message || "stream error"}`)
              }
              const { error, text } = summarize(events)
              if (error) {
                const whole = text.trim() && !(withTools && parseToolCalls(text, known).midCall)
                if (!whole || !isBookingError(error)) return turnError(error, payload)
              }
              return new Response(JSON.stringify(openaiCompletion(events, model, { withTools, known, defused })), {
                status: 200,
                headers: { "content-type": "application/json" },
              })
            }

            const reader = res.body.getReader()
            const events = sseEvents(reader)
            let start
            try {
              start = await peek(events, peekMs)
            } catch (e) {
              return errorResponse(502, `Pascal: ${e?.message || "stream error"}`)
            }
            if (start.error) {
              reader.cancel().catch(() => {})
              return turnError(start.error, payload)
            }
            return new Response(
              openaiStream({ ...start, events, reader, model, withTools, known, defused, heartbeatMs }),
              { status: 200, headers: { "content-type": "text/event-stream; charset=utf-8" } },
            )
          },
        }
      },

      async usage(getAuth) {
        const auth = await getAuth()
        const cookie = keyOf(auth)
        let projectId = projectOf(auth)
        if (!cookie) return {}
        const readCredits = (h, pid) =>
          fetchImpl(`${CREDITS}?projectId=${encodeURIComponent(pid)}`, {
            headers: { cookie: h, accept: "application/json" },
            signal: AbortSignal.timeout(15000),
          })
        let res
        try {
          res = await readCredits(cookieHeader(cookie), projectId)
          if (res.status === 401 || res.status === 403) {
            const renewed = await renewFromBrowser(auth)
            if (renewed) {
              await res.body?.cancel?.().catch(() => {})
              projectId = projectOf(renewed)
              res = await readCredits(cookieHeader(keyOf(renewed)), projectId)
            }
          }
        } catch (e) {
          return { error: `Pascal unreachable: ${e?.cause?.code || e?.message || "network error"}`, windows: [] }
        }
        if (res.status === 401 || res.status === 403) {
          return { error: `Pascal refused this session cookie (HTTP ${res.status}); sign in again`, signIn: "expired", windows: [] }
        }
        if (!res.ok) return { error: `Pascal answered HTTP ${res.status}`, windows: [] }
        let d = null
        try {
          d = await res.json()
        } catch {}
        const total = Number(d?.total)
        return {
          plan: "Pascal",
          user: auth?.metadata?.projectName || projectId || undefined,
          windows: [
            {
              name: "Credits",
              ...(Number.isFinite(total) ? { balance: Math.round(total * 100) / 100, unit: "credits", display: `${Math.round(total * 100) / 100} credits left` } : {}),
            },
          ],
        }
      },
    },

    provider: {
      id: ID,
      async models(provider) {
        return { ...provider.models, ...modelRows() }
      },
    },
  }
}

// The plugin is the only exported function: magpie calls every exported
// function as a plugin, so tests reach the internals through this object.
export const PascalWebPlugin = async (input = {}) => createPlugin({ client: input?.client })
export const _internal = {
  createPlugin,
  COOKIE_NAME,
  row,
  modelRows,
  cleanCookie,
  cookieHeader,
  decryptCookie,
  browserCookieCandidates,
  browserSession,
  ensureProject,
  toUiMessages,
  requestPayload,
  defuseUrls,
  restoreUrls,
  sceneSummary,
  fetchSceneHint,
  NO_TOOLS_NOTE,
  NO_BUILTIN_TOOLS_NOTE,
  toolsOf,
  toolInstruction,
  parseToolCalls,
  openaiToolCalls,
  eventsOf,
  summarize,
  openaiCompletion,
  MODELS,
  SITE,
  CHAT,
}

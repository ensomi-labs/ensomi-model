#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Hardened sequential, fail-closed, least-privilege ACP stdio bridge for `agy acp`.
 *
 * `agy acp` configures session `model` and `thought_level` via ACP `session/set_config_option`
 * after `session/new` rather than via CLI flags. `model` MUST be applied and awaited first,
 * followed sequentially by `thought_level`, because changing `model` resets available/default
 * thinking levels.
 *
 * Security & fail-closed guarantees:
 * - Spawns `agy acp --sandbox --include-default-customizations=false` (WITHOUT
 *   `--dangerously-skip-permissions`) with `RELAY_ROLE=subagent` in the child environment.
 * - Least-privilege permission mediation: ONLY `call_mcp_tool` permission requests targeting
 *   an MCP server explicitly registered by the client in `session/new` (`params.mcpServers`)
 *   are marked `_meta.is_mcp_tool_approval = true` for client approval. All shell, filesystem,
 *   edit, or unknown tool permission requests are immediately cancelled fail-closed.
 * - Requires `result.configOptions` to contain EXACTLY 1 `model` entry matching `targetModel`
 *   and (after thought-level pinning) EXACTLY 1 `thought_level` entry matching `targetThoughtLevel`.
 *   Duplicate, missing, or contradictory `configOptions` entries fail closed.
 * - Rejects malformed non-JSON lines on child stdout by failing all pending client requests
 *   with JSON-RPC error `-32001`, terminating the child, and exiting non-zero.
 * - On child `close` (after stdout drains), if ANY client request remains unanswered (even if
 *   the child exited with code 0), emits JSON-RPC error `-32001` for every pending request and
 *   exits non-zero.
 * - Forwards `SIGINT` and `SIGTERM` cleanly to the child process.
 */

import { spawn } from 'node:child_process'
import process from 'node:process'
import readline from 'node:readline'

function parseArgs(argv) {
  let model = 'gemini-4-neon'
  let thoughtLevel = 'medium'
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--model') {
      const value = argv[i + 1]
      if (!value || value.startsWith('--')) {
        throw new Error('Missing value for --model')
      }
      model = value
      i += 1
    } else if (arg === '--thought-level') {
      const value = argv[i + 1]
      if (!value || value.startsWith('--')) {
        throw new Error('Missing value for --thought-level')
      }
      thoughtLevel = value
      i += 1
    } else {
      throw new Error(`Unknown argument: ${arg}`)
    }
  }
  return { model, thoughtLevel }
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function isValidJsonRpcResponse(msg) {
  if (msg.jsonrpc !== '2.0') {
    return false
  }
  const hasResultProp = Object.prototype.hasOwnProperty.call(msg, 'result')
  const hasErrorProp = Object.prototype.hasOwnProperty.call(msg, 'error')
  // JSON-RPC 2.0 responses must contain exclusively `result` OR valid object `error`.
  if (hasResultProp === hasErrorProp) {
    return false
  }
  if (hasResultProp) {
    return msg.result !== undefined
  }
  return (
    isPlainObject(msg.error) &&
    typeof msg.error.code === 'number' &&
    Number.isInteger(msg.error.code) &&
    typeof msg.error.message === 'string'
  )
}

function getUniqueConfigOptionCurrentValue(configOptions, configId) {
  if (!Array.isArray(configOptions)) {
    return { ok: false, reason: 'configOptions is not an array', value: undefined }
  }
  const matches = configOptions.filter((item) => isPlainObject(item) && item.id === configId)
  if (matches.length === 0) {
    return { ok: false, reason: `missing configOption '${configId}'`, value: undefined }
  }
  if (matches.length > 1) {
    return {
      ok: false,
      reason: `duplicate configOption '${configId}' (${matches.length} entries)`,
      value: undefined,
    }
  }
  const entry = matches[0]
  const candidateValues = []
  for (const field of ['currentValue', 'cur', 'value']) {
    if (typeof entry[field] === 'string') {
      candidateValues.push(entry[field])
    }
  }
  if (candidateValues.length === 0) {
    return { ok: false, reason: `configOption '${configId}' has no string currentValue`, value: undefined }
  }
  const distinct = new Set(candidateValues)
  if (distinct.size > 1) {
    return {
      ok: false,
      reason: `contradictory value fields on configOption '${configId}': ${Array.from(distinct).join(', ')}`,
      value: undefined,
    }
  }
  return { ok: true, reason: null, value: candidateValues[0] }
}

function extractMcpServerNames(mcpServers) {
  const names = new Set()
  if (!Array.isArray(mcpServers)) {
    return names
  }
  for (const server of mcpServers) {
    if (isPlainObject(server) && typeof server.name === 'string' && server.name.trim()) {
      names.add(server.name)
    }
  }
  return names
}

function extractRequestedMcpServerName(toolCall) {
  if (!isPlainObject(toolCall)) {
    return null
  }
  const fromArgs = isPlainObject(toolCall.args) && typeof toolCall.args.ServerName === 'string'
    ? toolCall.args.ServerName
    : null
  const fromRaw = isPlainObject(toolCall.rawInput) && typeof toolCall.rawInput.ServerName === 'string'
    ? toolCall.rawInput.ServerName
    : null
  if (fromArgs !== null && fromRaw !== null && fromArgs !== fromRaw) {
    return null
  }
  return fromArgs ?? fromRaw
}

let targetModel
let targetThoughtLevel
try {
  const parsed = parseArgs(process.argv.slice(2))
  targetModel = parsed.model
  targetThoughtLevel = parsed.thoughtLevel
} catch (err) {
  process.stderr.write(`[agy-acp-bridge] ${err instanceof Error ? err.message : String(err)}\n`)
  process.exit(2)
}

const child = spawn(
  'agy',
  ['acp', '--sandbox', '--include-default-customizations=false'],
  {
    cwd: process.cwd(),
    env: { ...process.env, RELAY_ROLE: 'subagent' },
    stdio: ['pipe', 'pipe', 'pipe'],
  },
)

child.stderr.on('data', (chunk) => {
  process.stderr.write(chunk)
})

// Track every client JSON-RPC request still awaiting a response from the bridge.
const pendingClientRequests = new Map()
// Track client request IDs already completed so duplicate responses fail closed.
const completedClientRequestIds = new Set()
// Track pending `session/new` requests -> { mcpServerNames }
const sessionNewClientMeta = new Map()
// Track `session/new` client request IDs currently in-flight during config pinning.
const inFlightSessionNewIds = new Set()
// Map from internal pin request ID -> { stage: 'model' | 'thought_level', sessionId, originalSessionNewResponse, mcpServerNames }
const pendingPinRequests = new Map()
// Map from active sessionId -> Set of client-registered MCP server names allowed for permission approval
const allowedMcpServersBySession = new Map()

let internalIdCounter = 900_000
let finalized = false
let fatalErrorOccurred = false
let childClosed = false
let childRlClosed = false
let childCloseInfo = { code: null, signal: null }

function sendToChild(obj) {
  if (!child.stdin.destroyed && child.stdin.writable) {
    child.stdin.write(`${JSON.stringify(obj)}\n`)
  }
}

function sendToClient(obj) {
  if (!process.stdout.destroyed && process.stdout.writable) {
    process.stdout.write(`${JSON.stringify(obj)}\n`)
  }
}

function failClientRequest(requestId, reason, detail) {
  pendingClientRequests.delete(requestId)
  sessionNewClientMeta.delete(requestId)
  inFlightSessionNewIds.delete(requestId)
  completedClientRequestIds.add(requestId)
  const summary = `[agy-acp-bridge] ${reason}`
  process.stderr.write(`${summary}${detail !== undefined ? `: ${JSON.stringify(detail)}` : ''}\n`)
  sendToClient({
    jsonrpc: '2.0',
    id: requestId,
    error: {
      code: -32001,
      message: summary,
      ...(detail !== undefined ? { data: detail } : {}),
    },
  })
}

function failAllPendingRequests(reason, detail) {
  const alreadyFailed = new Set()
  for (const state of pendingPinRequests.values()) {
    const id = state.originalSessionNewResponse.id
    if (!alreadyFailed.has(id)) {
      alreadyFailed.add(id)
      failClientRequest(id, `${reason} (during session/set_config_option(${state.stage}))`, detail)
    }
  }
  pendingPinRequests.clear()
  inFlightSessionNewIds.clear()

  for (const [id, info] of Array.from(pendingClientRequests.entries())) {
    if (!alreadyFailed.has(id)) {
      alreadyFailed.add(id)
      failClientRequest(id, `${reason} (while awaiting response for '${info.method}')`, detail)
    }
  }
  pendingClientRequests.clear()
  sessionNewClientMeta.clear()
  return alreadyFailed.size
}

function terminateChild(signal = 'SIGTERM') {
  if (child.exitCode === null && child.signalCode === null) {
    try {
      child.kill(signal)
    } catch {
      // ignore if already exited
    }
  }
}

function abortOnFatalProtocolError(reason, detail) {
  if (fatalErrorOccurred) {
    return
  }
  fatalErrorOccurred = true
  process.exitCode = 1
  failAllPendingRequests(reason, detail)
  if (!child.stdin.destroyed) {
    child.stdin.end()
  }
  terminateChild('SIGTERM')
  const forceKill = setTimeout(() => {
    terminateChild('SIGKILL')
    process.exit(1)
  }, 1500)
  forceKill.unref()
}

function maybeFinalize() {
  if (finalized || !childClosed || !childRlClosed) {
    return
  }
  finalized = true

  if (fatalErrorOccurred) {
    process.exit(1)
  }

  const unansweredCount = failAllPendingRequests(
    'agy acp exited with unanswered JSON-RPC request(s)',
    { code: childCloseInfo.code, signal: childCloseInfo.signal },
  )
  if (unansweredCount > 0) {
    process.exit(1)
  }

  if (childCloseInfo.signal) {
    process.removeAllListeners(childCloseInfo.signal)
    process.kill(process.pid, childCloseInfo.signal)
    return
  }
  process.exit(childCloseInfo.code ?? 0)
}

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    terminateChild(sig)
    const fallback = setTimeout(() => {
      terminateChild('SIGKILL')
      process.exit(sig === 'SIGINT' ? 130 : 143)
    }, 1500)
    fallback.unref()
  })
}

const clientRl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })
clientRl.on('line', (line) => {
  if (!line.trim()) {
    return
  }
  let msg
  try {
    msg = JSON.parse(line)
  } catch (err) {
    process.stderr.write(
      `[agy-acp-bridge] Ignoring malformed JSON on client stdin: ${err instanceof Error ? err.message : String(err)}\n`,
    )
    return
  }
  if (!isPlainObject(msg)) {
    process.stderr.write('[agy-acp-bridge] Ignoring non-object JSON message on client stdin\n')
    return
  }

  const isRequest = typeof msg.method === 'string' && msg.id !== undefined && msg.id !== null
  if (isRequest) {
    completedClientRequestIds.delete(msg.id)
    if (msg.method === 'session/new') {
      pendingClientRequests.set(msg.id, { method: msg.method })
      sessionNewClientMeta.set(msg.id, {
        mcpServerNames: extractMcpServerNames(msg.params?.mcpServers),
      })
    } else if (msg.method === 'session/load' || msg.method === 'session/resume') {
      const sid = typeof msg.params?.sessionId === 'string' ? msg.params.sessionId : null
      const mcpServerNames = extractMcpServerNames(msg.params?.mcpServers)
      if (sid) {
        // Immediately revoke prior MCP grants for this session before forwarding replacement.
        allowedMcpServersBySession.delete(sid)
      }
      pendingClientRequests.set(msg.id, {
        method: msg.method,
        sessionId: sid,
        mcpServerNames,
      })
    } else {
      pendingClientRequests.set(msg.id, { method: msg.method })
      if (msg.method === 'session/close' && typeof msg.params?.sessionId === 'string') {
        allowedMcpServersBySession.delete(msg.params.sessionId)
      }
    }
  }
  sendToChild(msg)
})
clientRl.on('close', () => {
  if (!child.stdin.destroyed) {
    child.stdin.end()
  }
})

const childRl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity })
childRl.on('line', (line) => {
  if (fatalErrorOccurred) {
    return
  }
  if (!line.trim()) {
    return
  }
  let msg
  try {
    msg = JSON.parse(line)
  } catch (err) {
    abortOnFatalProtocolError('Malformed non-JSON line on agy acp stdout', {
      line: line.slice(0, 500),
      error: err instanceof Error ? err.message : String(err),
    })
    return
  }
  if (!isPlainObject(msg)) {
    abortOnFatalProtocolError('Unexpected non-object JSON payload on agy acp stdout', {
      line: line.slice(0, 500),
    })
    return
  }

  // Reject non-string `method` (e.g. `method: null`) or invalid JSON-RPC 2.0 frames BEFORE any routing.
  const hasMethodProp = Object.prototype.hasOwnProperty.call(msg, 'method')
  if (hasMethodProp && (typeof msg.method !== 'string' || msg.jsonrpc !== '2.0')) {
    abortOnFatalProtocolError(
      'Malformed JSON-RPC request/notification on agy acp stdout (invalid jsonrpc version or non-string method)',
      { id: msg.id },
    )
    return
  }

  // Least-privilege permission mediation for ACP tool calls.
  if (msg.method === 'session/request_permission' && msg.id !== undefined && msg.id !== null) {
    const params = isPlainObject(msg.params) ? msg.params : {}
    const sid = typeof params.sessionId === 'string' ? params.sessionId : null
    const allowedServers = sid ? allowedMcpServersBySession.get(sid) : undefined
    const toolCall = isPlainObject(params.toolCall) ? params.toolCall : null
    const toolName = typeof toolCall?.name === 'string' ? toolCall.name : ''
    const serverName = extractRequestedMcpServerName(toolCall)

    const isAllowedRequestMcpTool =
      toolName === 'call_mcp_tool' &&
      allowedServers instanceof Set &&
      typeof serverName === 'string' &&
      allowedServers.has(serverName)

    if (isAllowedRequestMcpTool) {
      const existingMeta = isPlainObject(params._meta) ? params._meta : {}
      sendToClient({
        ...msg,
        params: {
          ...params,
          _meta: { ...existingMeta, is_mcp_tool_approval: true },
        },
      })
      return
    }

    process.stderr.write(
      `[agy-acp-bridge] Denied non-request-MCP permission request (tool=${toolName || '<unknown>'}, server=${serverName ?? '<none>'})\n`,
    )
    sendToChild({
      jsonrpc: '2.0',
      id: msg.id,
      result: { outcome: { outcome: 'cancelled' } },
    })
    return
  }

  // Validate every JSON-RPC response message before routing.
  const isResponse = msg.id !== undefined && !hasMethodProp
  if (isResponse && !isValidJsonRpcResponse(msg)) {
    abortOnFatalProtocolError(
      'Malformed JSON-RPC response on agy acp stdout (must be jsonrpc 2.0 with exclusively result or valid error)',
      { id: msg.id },
    )
    return
  }

  // Handle responses to our internal sequential pinning requests.
  if (isResponse && pendingPinRequests.has(msg.id)) {
    const state = pendingPinRequests.get(msg.id)
    pendingPinRequests.delete(msg.id)
    const originalId = state.originalSessionNewResponse.id

    if (msg.error) {
      failClientRequest(
        originalId,
        `session/set_config_option(${state.stage}) returned JSON-RPC error`,
        msg.error,
      )
      return
    }

    const configOptions = msg.result?.configOptions
    if (state.stage === 'model') {
      const modelCheck = getUniqueConfigOptionCurrentValue(configOptions, 'model')
      if (!modelCheck.ok || modelCheck.value !== targetModel) {
        failClientRequest(
          originalId,
          `Failed to confirm unique ACP model='${targetModel}' (${modelCheck.reason ?? `observed '${String(modelCheck.value)}'`})`,
          {
            expected: targetModel,
            observed: modelCheck.value ?? null,
            reason: modelCheck.reason,
            configOptions: configOptions ?? null,
          },
        )
        return
      }

      const thoughtReqId = `__alint_pin_thought_${(internalIdCounter += 1)}`
      pendingPinRequests.set(thoughtReqId, {
        stage: 'thought_level',
        sessionId: state.sessionId,
        originalSessionNewResponse: state.originalSessionNewResponse,
        mcpServerNames: state.mcpServerNames,
      })
      sendToChild({
        jsonrpc: '2.0',
        id: thoughtReqId,
        method: 'session/set_config_option',
        params: {
          sessionId: state.sessionId,
          configId: 'thought_level',
          value: targetThoughtLevel,
        },
      })
      return
    }

    if (state.stage === 'thought_level') {
      const modelCheck = getUniqueConfigOptionCurrentValue(configOptions, 'model')
      const thoughtCheck = getUniqueConfigOptionCurrentValue(configOptions, 'thought_level')
      if (
        !modelCheck.ok ||
        modelCheck.value !== targetModel ||
        !thoughtCheck.ok ||
        thoughtCheck.value !== targetThoughtLevel
      ) {
        failClientRequest(
          originalId,
          `Failed to confirm unique ACP config model='${targetModel}', thought_level='${targetThoughtLevel}' (model: ${modelCheck.reason ?? modelCheck.value}, thought_level: ${thoughtCheck.reason ?? thoughtCheck.value})`,
          {
            expected: { model: targetModel, thought_level: targetThoughtLevel },
            observed: { model: modelCheck.value ?? null, thought_level: thoughtCheck.value ?? null },
            reasons: { model: modelCheck.reason, thought_level: thoughtCheck.reason },
            configOptions: configOptions ?? null,
          },
        )
        return
      }

      if (state.mcpServerNames.size > 0) {
        allowedMcpServersBySession.set(state.sessionId, state.mcpServerNames)
      } else {
        allowedMcpServersBySession.delete(state.sessionId)
      }
      inFlightSessionNewIds.delete(originalId)
      pendingClientRequests.delete(originalId)
      completedClientRequestIds.add(originalId)
      const updatedResponse = {
        ...state.originalSessionNewResponse,
        result: {
          ...state.originalSessionNewResponse.result,
          configOptions,
        },
      }
      sendToClient(updatedResponse)
      return
    }
  }

  // Reject duplicate response for an in-flight `session/new` whose config pinning has not completed.
  if (isResponse && inFlightSessionNewIds.has(msg.id)) {
    abortOnFatalProtocolError(
      'Duplicate session/new response received while config pinning is still in flight',
      { id: msg.id },
    )
    return
  }

  // Intercept `session/new` response to perform sequential fail-closed model -> thought_level pinning.
  if (isResponse && sessionNewClientMeta.has(msg.id)) {
    const meta = sessionNewClientMeta.get(msg.id)
    sessionNewClientMeta.delete(msg.id)
    if (msg.error) {
      pendingClientRequests.delete(msg.id)
      completedClientRequestIds.add(msg.id)
      sendToClient(msg)
      return
    }
    const sessionId = msg.result?.sessionId
    if (!sessionId || typeof sessionId !== 'string') {
      failClientRequest(msg.id, 'session/new succeeded without a string sessionId', msg.result ?? null)
      return
    }

    // Clear any prior MCP grants on a reused sessionId until pinning succeeds.
    allowedMcpServersBySession.delete(sessionId)
    inFlightSessionNewIds.add(msg.id)
    const modelReqId = `__alint_pin_model_${(internalIdCounter += 1)}`
    pendingPinRequests.set(modelReqId, {
      stage: 'model',
      sessionId,
      originalSessionNewResponse: msg,
      mcpServerNames: meta.mcpServerNames,
    })
    sendToChild({
      jsonrpc: '2.0',
      id: modelReqId,
      method: 'session/set_config_option',
      params: {
        sessionId,
        configId: 'model',
        value: targetModel,
      },
    })
    return
  }

  // Regular JSON-RPC response MUST match a currently live pending client request.
  if (isResponse) {
    if (!pendingClientRequests.has(msg.id)) {
      const reason = completedClientRequestIds.has(msg.id)
        ? 'Duplicate JSON-RPC response for already-completed client request ID'
        : 'Unexpected JSON-RPC response for unknown client request ID'
      abortOnFatalProtocolError(reason, { id: msg.id })
      return
    }
    const reqInfo = pendingClientRequests.get(msg.id)
    pendingClientRequests.delete(msg.id)
    completedClientRequestIds.add(msg.id)

    if (reqInfo.method === 'session/load' || reqInfo.method === 'session/resume') {
      const responseSid =
        typeof msg.result?.sessionId === 'string' && msg.result.sessionId
          ? msg.result.sessionId
          : reqInfo.sessionId
      if (msg.error) {
        if (reqInfo.sessionId) {
          allowedMcpServersBySession.delete(reqInfo.sessionId)
        }
      } else if (responseSid) {
        if (reqInfo.mcpServerNames instanceof Set && reqInfo.mcpServerNames.size > 0) {
          allowedMcpServersBySession.set(responseSid, reqInfo.mcpServerNames)
        } else {
          allowedMcpServersBySession.delete(responseSid)
        }
      }
    }
  }

  sendToClient(msg)
})

childRl.on('close', () => {
  childRlClosed = true
  maybeFinalize()
})

child.on('error', (err) => {
  if (!finalized) {
    finalized = true
    failAllPendingRequests('agy acp child process error', { message: err.message })
    process.stderr.write(`[agy-acp-bridge] Failed to spawn agy acp: ${err.message}\n`)
    process.exit(1)
  }
})

child.on('close', (code, signal) => {
  childClosed = true
  childCloseInfo = { code, signal }
  maybeFinalize()
})

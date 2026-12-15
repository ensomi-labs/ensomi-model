// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ensomi Labs

/**
 * Minimal ACP stdio bridge for `agy acp` used by `@alint-js/model-adapter-acp`.
 *
 * `agy acp` configures session `model` and `thought_level` via ACP `session/set_config_option`
 * after `session/new` rather than via CLI flags on `agy acp`. This bridge spawns
 * `agy acp --dangerously-skip-permissions --include-default-customizations=false` (so request-scoped
 * loopback MCP reporting tools from `@alint-js` execute non-interactively without workspace hook
 * noise) and pins `model = gemini-4-neon` + `thought_level = high` on every newly created ACP session
 * before forwarding the `session/new` response to `@alint-js`.
 */

import { spawn } from 'node:child_process'
import process from 'node:process'
import readline from 'node:readline'

function parseArgs(argv) {
  let model = 'gemini-4-neon'
  let thoughtLevel = 'high'
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--model' && argv[i + 1]) {
      model = argv[i + 1]
      i += 1
    } else if (argv[i] === '--thought-level' && argv[i + 1]) {
      thoughtLevel = argv[i + 1]
      i += 1
    }
  }
  return { model, thoughtLevel }
}

const { model: targetModel, thoughtLevel: targetThoughtLevel } = parseArgs(process.argv.slice(2))

const child = spawn(
  'agy',
  ['acp', '--dangerously-skip-permissions', '--include-default-customizations=false'],
  {
    cwd: process.cwd(),
    env: process.env,
    stdio: ['pipe', 'pipe', 'pipe'],
  },
)

child.stderr.on('data', (chunk) => {
  process.stderr.write(chunk)
})

const sessionNewClientIds = new Set()
const pendingPinRequests = new Map()
let internalIdCounter = 900_000

function sendToChild(obj) {
  child.stdin.write(`${JSON.stringify(obj)}\n`)
}

function sendToClient(obj) {
  process.stdout.write(`${JSON.stringify(obj)}\n`)
}

const clientRl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })
clientRl.on('line', (line) => {
  if (!line.trim()) {
    return
  }
  try {
    const msg = JSON.parse(line)
    if (msg && msg.method === 'session/new' && msg.id !== undefined) {
      sessionNewClientIds.add(msg.id)
    }
    sendToChild(msg)
  } catch {
    child.stdin.write(`${line}\n`)
  }
})
clientRl.on('close', () => {
  child.stdin.end()
})

const childRl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity })
childRl.on('line', (line) => {
  if (!line.trim()) {
    return
  }
  let msg
  try {
    msg = JSON.parse(line)
  } catch {
    process.stdout.write(`${line}\n`)
    return
  }

  if (msg && msg.id !== undefined && pendingPinRequests.has(msg.id)) {
    const state = pendingPinRequests.get(msg.id)
    pendingPinRequests.delete(msg.id)
    if (msg.error) {
      process.stderr.write(`[agy-acp-bridge] session/set_config_option failed: ${JSON.stringify(msg.error)}\n`)
    }
    state.remaining -= 1
    if (state.remaining === 0) {
      sendToClient(state.originalSessionNewResponse)
    }
    return
  }

  if (msg && msg.id !== undefined && sessionNewClientIds.has(msg.id)) {
    sessionNewClientIds.delete(msg.id)
    const sessionId = msg.result?.sessionId
    if (!sessionId) {
      sendToClient(msg)
      return
    }
    const modelReqId = `__alint_pin_model_${(internalIdCounter += 1)}`
    const thoughtReqId = `__alint_pin_thought_${(internalIdCounter += 1)}`
    const pinState = {
      originalSessionNewResponse: msg,
      remaining: 2,
    }
    pendingPinRequests.set(modelReqId, pinState)
    pendingPinRequests.set(thoughtReqId, pinState)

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
    sendToChild({
      jsonrpc: '2.0',
      id: thoughtReqId,
      method: 'session/set_config_option',
      params: {
        sessionId,
        configId: 'thought_level',
        value: targetThoughtLevel,
      },
    })
    return
  }

  sendToClient(msg)
})

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal)
    return
  }
  process.exit(code ?? 0)
})

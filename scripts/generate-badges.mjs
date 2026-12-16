#!/usr/bin/env node
/**
 * Parse `cargo llvm-cov` JSON/summary outputs and `cargo test` logs to generate
 * Shields.io Endpoint JSON files (`coverage.json` and `tests.json`).
 */

import fs from 'node:fs'
import path from 'node:path'

function parseArgs(argv) {
  const get = (flag, fallback) => {
    const idx = argv.indexOf(flag)
    return idx !== -1 && idx + 1 < argv.length ? argv[idx + 1] : fallback
  }
  return {
    covJson: get('--cov-json', 'coverage/coverage.json'),
    summaryTxt: get('--summary', 'coverage/summary.txt'),
    testLog: get('--test-log', 'coverage/test-output.txt'),
    outDir: get('--out-dir', 'coverage/badges'),
  }
}

function readLineCoveragePercent(covJsonPath, summaryTxtPath) {
  if (fs.existsSync(covJsonPath)) {
    const parsed = JSON.parse(fs.readFileSync(covJsonPath, 'utf8'))
    const entry = parsed?.data?.[0]
    const pct = entry?.totals?.lines?.percent ?? entry?.summary?.lines?.percent
    if (typeof pct === 'number' && Number.isFinite(pct)) {
      return pct
    }
  }
  if (fs.existsSync(summaryTxtPath)) {
    const lines = fs.readFileSync(summaryTxtPath, 'utf8').split(/\r?\n/)
    const totalLine = lines.find((line) => /^\s*TOTAL\s+/.test(line))
    if (totalLine) {
      const matches = totalLine.match(/(\d+(?:\.\d+)?)%/g)
      const last = matches?.[matches.length - 1]
      if (last) {
        return Number.parseFloat(last.replace('%', ''))
      }
    }
  }
  throw new Error(`Unable to read line coverage percentage from ${covJsonPath} or ${summaryTxtPath}`)
}

function readTestCounts(testLogPath) {
  if (!fs.existsSync(testLogPath)) {
    return null
  }
  const text = fs.readFileSync(testLogPath, 'utf8')
  let passed = 0
  let failed = 0
  let matched = 0
  const regex = /test result:\s+\w+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;/g
  for (const m of text.matchAll(regex)) {
    passed += Number.parseInt(m[1], 10)
    failed += Number.parseInt(m[2], 10)
    matched += 1
  }
  if (matched === 0) return null
  return { passed, failed }
}

function coverageColor(pct) {
  if (pct >= 85) return 'brightgreen'
  if (pct >= 70) return 'green'
  if (pct >= 55) return 'yellowgreen'
  if (pct >= 40) return 'yellow'
  return 'orange'
}

const args = parseArgs(process.argv.slice(2))
const pct = readLineCoveragePercent(args.covJson, args.summaryTxt)
const tests = readTestCounts(args.testLog)

fs.mkdirSync(args.outDir, { recursive: true })

const covBadge = {
  schemaVersion: 1,
  label: 'coverage',
  message: `${pct.toFixed(1)}%`,
  color: coverageColor(pct),
}
fs.writeFileSync(path.join(args.outDir, 'coverage.json'), `${JSON.stringify(covBadge, null, 2)}\n`)

if (tests) {
  const testsBadge = {
    schemaVersion: 1,
    label: 'tests',
    message:
      tests.failed > 0
        ? `${tests.passed} passing, ${tests.failed} failed`
        : `${tests.passed} passing`,
    color: tests.failed > 0 ? 'red' : 'brightgreen',
  }
  fs.writeFileSync(path.join(args.outDir, 'tests.json'), `${JSON.stringify(testsBadge, null, 2)}\n`)
  console.log(`Generated badges: coverage=${covBadge.message}, tests=${testsBadge.message}`)
} else {
  console.log(`Generated coverage badge: coverage=${covBadge.message} (no test log found)`)
}

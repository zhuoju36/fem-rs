#!/usr/bin/env node
/**
 * 将 crates/fem-wasm/pkg（Node.js CJS）与 crates/fem-wasm/pkg-web（Browser ESM）
 * 组装为可直接发布到 npm 的 @building-in-one/fem-wasm 包目录（dist/npm）。
 */

import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const repoRoot = resolve(fileURLToPath(new URL('.', import.meta.url)), '..')
const args = process.argv.slice(2)

function getFlag(flag) {
  const idx = args.indexOf(flag)
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : undefined
}

function readWorkspaceVersion() {
  const toml = readFileSync(join(repoRoot, 'Cargo.toml'), 'utf8')
  const match = /\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"/m.exec(toml)
  if (!match) {
    throw new Error('Could not read workspace.package.version from Cargo.toml')
  }
  return match[1]
}

const rawVersion = getFlag('--version') || readWorkspaceVersion()
const version = rawVersion.replace(/^v/, '')

const nodePkgDir = join(repoRoot, 'crates/fem-wasm/pkg')
const webPkgDir = join(repoRoot, 'crates/fem-wasm/pkg-web')
const outDir = join(repoRoot, 'dist/npm')

if (!existsSync(join(nodePkgDir, 'femrs.js'))) {
  throw new Error(`Missing Node.js WASM build at ${nodePkgDir}/femrs.js`)
}

rmSync(outDir, { recursive: true, force: true })
mkdirSync(outDir, { recursive: true })

// Node.js CJS artifacts in package root
for (const file of ['femrs.js', 'femrs.d.ts', 'femrs_bg.wasm', 'femrs_bg.wasm.d.ts', 'VERSION.json']) {
  const src = join(nodePkgDir, file)
  if (existsSync(src)) {
    cpSync(src, join(outDir, file))
  }
}

// Optional Browser ESM artifacts in ./web
const hasWeb = existsSync(join(webPkgDir, 'femrs.js'))
if (hasWeb) {
  const webOut = join(outDir, 'web')
  mkdirSync(webOut, { recursive: true })
  for (const file of ['femrs.js', 'femrs.d.ts', 'femrs_bg.wasm', 'femrs_bg.wasm.d.ts']) {
    const src = join(webPkgDir, file)
    if (existsSync(src)) {
      cpSync(src, join(webOut, file))
    }
  }
  writeFileSync(join(webOut, 'package.json'), JSON.stringify({ type: 'module' }, null, 2) + '\n')
}

// Legal & docs
for (const file of ['LICENSE', 'README.md']) {
  const src = join(repoRoot, file)
  if (existsSync(src)) {
    cpSync(src, join(outDir, file))
  }
}

const exportsMap = {
  '.': {
    types: './femrs.d.ts',
    default: './femrs.js',
  },
}
if (hasWeb) {
  exportsMap['./web'] = {
    types: './web/femrs.d.ts',
    default: './web/femrs.js',
  }
}

const pkgJson = {
  name: '@building-in-one/fem-wasm',
  version,
  description: 'Prebuilt WebAssembly finite-element solver kernel (fem-rs) for BiO',
  license: 'MIT',
  publishConfig: {
    access: 'public',
  },
  repository: {
    type: 'git',
    url: 'git+https://github.com/zhuoju36/fem-rs.git',
    directory: 'crates/fem-wasm',
  },
  homepage: 'https://github.com/zhuoju36/fem-rs#readme',
  bugs: {
    url: 'https://github.com/zhuoju36/fem-rs/issues',
  },
  main: './femrs.js',
  types: './femrs.d.ts',
  exports: exportsMap,
  files: [
    'femrs.js',
    'femrs.d.ts',
    'femrs_bg.wasm',
    'femrs_bg.wasm.d.ts',
    'VERSION.json',
    ...(hasWeb ? ['web'] : []),
    'LICENSE',
    'README.md',
  ],
  keywords: ['bio', 'building-in-one', 'fem', 'fea', 'structural-analysis', 'wasm', 'rust'],
}

writeFileSync(join(outDir, 'package.json'), JSON.stringify(pkgJson, null, 2) + '\n')
console.log(`Prepared ${pkgJson.name}@${pkgJson.version} in ${outDir} (web=${hasWeb})`)

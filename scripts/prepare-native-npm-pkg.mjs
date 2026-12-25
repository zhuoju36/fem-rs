#!/usr/bin/env node
/**
 * 将单个平台的原生 `femrs` 二进制组装为可直接发布到 npm 的平台包目录：
 * `@building-in-one/fem-native-<platform>-<arch>`（默认输出到 `dist/npm-native/<platform>-<arch>`）。
 *
 * 用法：
 *   node scripts/prepare-native-npm-pkg.mjs \
 *     --platform linux --arch x64 --binary target/release/femrs \
 *     [--version 0.3.7] [--version-json path/to/VERSION.json] [--out dist/npm-native/linux-x64]
 */

import {
  chmodSync,
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const SUPPORTED_TARGETS = new Set(['linux-x64', 'win32-x64', 'darwin-arm64'])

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

const platform = getFlag('--platform')
const arch = getFlag('--arch')
const binaryArg = getFlag('--binary')
if (!platform || !arch || !binaryArg) {
  throw new Error(
    'Usage: node scripts/prepare-native-npm-pkg.mjs --platform <linux|win32|darwin> --arch <x64|arm64> --binary <path>',
  )
}

const targetKey = `${platform}-${arch}`
if (!SUPPORTED_TARGETS.has(targetKey)) {
  throw new Error(
    `Unsupported native npm target "${targetKey}". Allowed: ${[...SUPPORTED_TARGETS].join(', ')}`,
  )
}

const binarySrc = resolve(process.cwd(), binaryArg)
if (!existsSync(binarySrc)) {
  throw new Error(`Missing native femrs binary at ${binarySrc}`)
}

const rawVersion = getFlag('--version') || readWorkspaceVersion()
const version = rawVersion.replace(/^v/, '')
const outDir = resolve(process.cwd(), getFlag('--out') || join(repoRoot, 'dist/npm-native', targetKey))
const binName = platform === 'win32' ? 'femrs.exe' : 'femrs'
const versionJsonArg = getFlag('--version-json')

rmSync(outDir, { recursive: true, force: true })
mkdirSync(join(outDir, 'bin'), { recursive: true })

const binDest = join(outDir, 'bin', binName)
cpSync(binarySrc, binDest)
if (platform !== 'win32') {
  chmodSync(binDest, 0o755)
}

const versionJsonDest = join(outDir, 'VERSION.json')
if (versionJsonArg && existsSync(resolve(process.cwd(), versionJsonArg))) {
  cpSync(resolve(process.cwd(), versionJsonArg), versionJsonDest)
} else {
  writeFileSync(
    versionJsonDest,
    JSON.stringify(
      {
        repo: 'zhuoju36/fem-rs',
        binary: binName,
        platform,
        arch,
        kernelVersion: version,
        protocolVersions: [1, 2],
        builtAt: new Date().toISOString(),
      },
      null,
      2,
    ) + '\n',
  )
}

for (const file of ['LICENSE', 'README.md']) {
  const src = join(repoRoot, file)
  if (existsSync(src)) {
    cpSync(src, join(outDir, file))
  }
}

writeFileSync(
  join(outDir, 'index.cjs'),
  `'use strict';\n` +
    `const path = require('node:path');\n` +
    `const binaryPath = path.join(__dirname, 'bin', ${JSON.stringify(binName)});\n` +
    `module.exports = {\n` +
    `  binaryPath,\n` +
    `  platform: ${JSON.stringify(platform)},\n` +
    `  arch: ${JSON.stringify(arch)},\n` +
    `  version: ${JSON.stringify(version)},\n` +
    `  protocolVersions: [1, 2],\n` +
    `};\n`,
)

writeFileSync(
  join(outDir, 'index.d.ts'),
  `export declare const binaryPath: string;\n` +
    `export declare const platform: ${JSON.stringify(platform)};\n` +
    `export declare const arch: ${JSON.stringify(arch)};\n` +
    `export declare const version: string;\n` +
    `export declare const protocolVersions: readonly [1, 2];\n`,
)

const pkgName = `@building-in-one/fem-native-${targetKey}`
const pkgJson = {
  name: pkgName,
  version,
  description: `Prebuilt native femrs sidecar binary (${targetKey}) for BiO`,
  license: 'MIT',
  publishConfig: {
    access: 'public',
  },
  os: [platform],
  cpu: [arch],
  repository: {
    type: 'git',
    url: 'git+https://github.com/zhuoju36/fem-rs.git',
    directory: 'crates/fem-cli',
  },
  homepage: 'https://github.com/zhuoju36/fem-rs#readme',
  bugs: {
    url: 'https://github.com/zhuoju36/fem-rs/issues',
  },
  main: './index.cjs',
  types: './index.d.ts',
  exports: {
    '.': {
      types: './index.d.ts',
      default: './index.cjs',
    },
    './package.json': './package.json',
    './VERSION.json': './VERSION.json',
  },
  files: ['bin', 'index.cjs', 'index.d.ts', 'VERSION.json', 'LICENSE', 'README.md'],
  keywords: ['bio', 'building-in-one', 'fem', 'fea', 'structural-analysis', 'native', 'sidecar', targetKey],
}

writeFileSync(join(outDir, 'package.json'), JSON.stringify(pkgJson, null, 2) + '\n')
console.log(`Prepared ${pkgJson.name}@${pkgJson.version} in ${outDir} (binary=bin/${binName})`)

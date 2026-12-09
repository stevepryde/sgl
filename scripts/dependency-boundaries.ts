// Crate dependency boundaries from the resolved cargo graph (architecture.md,
// netcode.md, rendering.md) and SGL3D's internal module-tree layer and stage
// boundaries (sgl3d-architecture.md AR-1).

import { existsSync, readFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";

export type ResolvedMetadata = {
  packages: Array<{ id: string; name: string; version: string }>;
  workspace_members: string[];
  resolve: {
    nodes: Array<{
      id: string;
      deps: Array<{ pkg: string; dep_kinds: Array<{ kind: string | null }> }>;
    }>;
  } | null;
};

/// Names of every package reachable from `root` through normal (non-dev,
/// non-build) dependency edges, excluding `root` itself.
export function normalDependencies(metadata: ResolvedMetadata, root: string): Set<string> {
  if (!metadata.resolve) throw new Error("cargo metadata did not return a resolved graph");
  const names = new Map(metadata.packages.map((p) => [p.id, p.name]));
  const nodes = new Map(metadata.resolve.nodes.map((n) => [n.id, n]));
  const rootId = metadata.workspace_members.find((id) => names.get(id) === root);
  if (!rootId) throw new Error(`${root} is not a workspace member`);
  const seen = new Set<string>();
  const stack = [rootId];
  while (stack.length > 0) {
    const node = nodes.get(stack.pop()!);
    if (!node) continue;
    for (const dep of node.deps) {
      if (!dep.dep_kinds.some((k) => k.kind === null)) continue;
      if (seen.has(dep.pkg)) continue;
      seen.add(dep.pkg);
      stack.push(dep.pkg);
    }
  }
  return new Set([...seen].map((id) => names.get(id) ?? id));
}

/// Packages that resolve to more than one version anywhere in the graph.
export function duplicateVersions(metadata: ResolvedMetadata): Map<string, string[]> {
  const versions = new Map<string, Set<string>>();
  for (const p of metadata.packages) {
    versions.set(p.name, (versions.get(p.name) ?? new Set()).add(p.version));
  }
  return new Map(
    [...versions].filter(([, v]) => v.size > 1).map(([name, v]) => [name, [...v].sort()]),
  );
}

export async function cargoMetadata(platform: string): Promise<ResolvedMetadata> {
  const proc = Bun.spawn(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", platform],
    { stdout: "pipe", stderr: "pipe" },
  );
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  if (exitCode !== 0) throw new Error(`cargo metadata failed: ${stderr.trim()}`);
  return JSON.parse(stdout) as ResolvedMetadata;
}

export async function hostTriple(): Promise<string> {
  const proc = Bun.spawn(["rustc", "-vV"], { stdout: "pipe" });
  const text = await new Response(proc.stdout).text();
  const host = text.match(/^host: (\S+)$/m)?.[1];
  if (!host) throw new Error("rustc -vV did not report a host triple");
  return host;
}

/// The features a workspace build for `platform` enables on package `name`,
/// as `cargo tree` resolves them. (`cargo metadata` unifies features across
/// targets, so it reports wasm32-only features on native too.)
export async function buildFeatures(name: string, platform: string): Promise<Set<string>> {
  const proc = Bun.spawn(
    ["cargo", "tree", "--workspace", "--locked", "--invert", name, "--depth", "0",
      "--format", "{p} {f}", "--target", platform],
    { stdout: "pipe", stderr: "pipe" },
  );
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  if (exitCode !== 0) throw new Error(`cargo tree failed: ${stderr.trim()}`);
  const line = stdout.split("\n").find((l) => l.startsWith(`${name} v`));
  if (!line) throw new Error(`cargo tree did not report ${name}`);
  const features = line.split(" ")[2] ?? "";
  return new Set(features.split(",").filter(Boolean));
}

export const SGL3D_LAYERS = [
  "content",
  "shading",
  "scene",
  "view",
  "stages",
  "renderer",
] as const;

export type Sgl3dLayer = (typeof SGL3D_LAYERS)[number];

const LAYER_RANK: Record<string, number> = Object.fromEntries(
  SGL3D_LAYERS.map((layer, index) => [layer, index]),
);

function stripCommentsAndStrings(source: string): string {
  let out = "";
  let i = 0;
  const n = source.length;
  while (i < n) {
    if (source.startsWith("//", i)) {
      const nl = source.indexOf("\n", i);
      if (nl === -1) break;
      out += "\n";
      i = nl + 1;
      continue;
    }
    if (source.startsWith("/*", i)) {
      let depth = 1;
      i += 2;
      while (i < n && depth > 0) {
        if (source.startsWith("/*", i)) {
          depth++;
          i += 2;
        } else if (source.startsWith("*/", i)) {
          depth--;
          i += 2;
        } else {
          if (source[i] === "\n") out += "\n";
          i++;
        }
      }
      out += " ";
      continue;
    }
    // Raw string r#"..."# or br#"..."#
    const rawMatch = /^(?:b?r)(#*)"/.exec(source.slice(i));
    if (rawMatch) {
      const hashes = rawMatch[1];
      const close = `"${hashes}`;
      i += rawMatch[0].length;
      const end = source.indexOf(close, i);
      i = end === -1 ? n : end + close.length;
      out += '""';
      continue;
    }
    if (source[i] === '"') {
      i++;
      while (i < n) {
        if (source[i] === "\\") i += 2;
        else if (source[i] === '"') {
          i++;
          break;
        } else i++;
      }
      out += '""';
      continue;
    }
    // Char literal (avoid lifetimes like 'a)
    if (source[i] === "'" && i + 2 < n && (source[i + 1] === "\\" || source[i + 2] === "'")) {
      i += source[i + 1] === "\\" ? 4 : 3;
      out += " ";
      continue;
    }
    out += source[i];
    i++;
  }
  return out;
}

function isTestCfgAttr(attrBody: string): boolean {
  // Match #[test] or #[cfg(test)] / #[cfg(all(test, ...))], but NOT #[cfg(any(test, feature = ...))].
  const compact = attrBody.replace(/\s+/g, "");
  if (compact === "test") return true;
  if (!compact.startsWith("cfg(") || !compact.endsWith(")")) return false;
  const inner = compact.slice(4, -1);
  if (inner === "test") return true;
  if (inner.startsWith("all(") && inner.endsWith(")")) {
    const parts = inner.slice(4, -1).split(",");
    return parts.includes("test");
  }
  return false;
}

function stripTestItems(cleanSource: string): string {
  let code = cleanSource;
  const attrRe = /#\s*\[\s*([^\]]+)\s*\]/g;
  while (true) {
    attrRe.lastIndex = 0;
    let found: RegExpExecArray | null = null;
    let m: RegExpExecArray | null;
    while ((m = attrRe.exec(code)) !== null) {
      if (isTestCfgAttr(m[1])) {
        found = m;
        break;
      }
    }
    if (!found) break;
    let cursor = found.index + found[0].length;
    // Skip any additional attributes attached to the same item
    while (cursor < code.length) {
      const ws = /^\s*/.exec(code.slice(cursor))![0].length;
      cursor += ws;
      if (code[cursor] === "#") {
        const closeAttr = code.indexOf("]", cursor);
        if (closeAttr === -1) break;
        cursor = closeAttr + 1;
      } else {
        break;
      }
    }
    // Skip item up to ';' or balanced '{ ... }'
    let depth = 0;
    let end = cursor;
    while (end < code.length) {
      const ch = code[end];
      if (ch === "{") {
        depth++;
      } else if (ch === "}") {
        depth--;
        if (depth === 0) {
          end++;
          break;
        }
      } else if (ch === ";" && depth === 0) {
        end++;
        break;
      }
      end++;
    }
    code = code.slice(0, found.index) + code.slice(end);
  }
  return code;
}

type ModuleNode = {
  modPath: string[];
  filePath: string;
  cleanCode: string;
};

function collectModules(srcRoot: string, filePath: string, modPath: string[], isModRoot: boolean, out: ModuleNode[]) {
  const raw = readFileSync(filePath, "utf8");
  const cleanCode = stripTestItems(stripCommentsAndStrings(raw));
  out.push({ modPath, filePath, cleanCode });

  const childBaseDir = isModRoot
    ? dirname(filePath)
    : join(dirname(filePath), modPath[modPath.length - 1]);

  const modDeclRe =
    /(?:#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]\s*)?(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/g;
  // Re-run with original non-stripped path strings if #[path = "..."] was stripped to ""
  const noComments = stripTestItems(
    raw
      .replace(/\/\/[^\n]*/g, "")
      .replace(/\/\*[\s\S]*?\*\//g, " "),
  );
  let match: RegExpExecArray | null;
  while ((match = modDeclRe.exec(noComments)) !== null) {
    const customPath = match[1];
    const childName = match[2];
    if (childName === "tests" || childName.endsWith("_tests") || childName === "test_support") {
      continue;
    }
    let childFile: string | null = null;
    let childIsModRoot = false;
    if (customPath) {
      const candidate = join(isModRoot ? dirname(filePath) : dirname(filePath), customPath);
      const nestedCandidate = join(childBaseDir, customPath);
      if (existsSync(nestedCandidate)) {
        childFile = nestedCandidate;
      } else if (existsSync(candidate)) {
        childFile = candidate;
      }
    } else {
      const direct = join(childBaseDir, `${childName}.rs`);
      const nested = join(childBaseDir, childName, "mod.rs");
      if (existsSync(direct)) {
        childFile = direct;
        childIsModRoot = false;
      } else if (existsSync(nested)) {
        childFile = nested;
        childIsModRoot = true;
      }
    }
    if (childFile) {
      collectModules(srcRoot, childFile, [...modPath, childName], childIsModRoot, out);
    }
  }
}

function parseRootReexports(libCleanCode: string): Map<string, { layer: string; stage?: string }> {
  const map = new Map<string, { layer: string; stage?: string }>();
  const useStmtRe = /\bpub(?:\s*\([^)]*\))?\s+use\s+(?:crate::)?([^;]+);/g;
  let m: RegExpExecArray | null;
  while ((m = useStmtRe.exec(libCleanCode)) !== null) {
    const expr = m[1].trim();
    const firstSeg = expr.split("::")[0]?.trim();
    if (!firstSeg || !(firstSeg in LAYER_RANK)) continue;
    const stageSeg = firstSeg === "stages" ? expr.split("::")[1]?.replace(/[{\s].*/, "") : undefined;
    const braceStart = expr.indexOf("{");
    if (braceStart !== -1) {
      const braceEnd = expr.lastIndexOf("}");
      const items = expr
        .slice(braceStart + 1, braceEnd === -1 ? undefined : braceEnd)
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      for (const item of items) {
        const aliasParts = item.split(/\s+as\s+/);
        const exported = (aliasParts[1] ?? aliasParts[0]).split("::").pop()!.trim();
        if (exported && exported !== "self") {
          map.set(exported, { layer: firstSeg, stage: stageSeg });
        }
      }
    } else {
      const aliasParts = expr.split(/\s+as\s+/);
      const exported = (aliasParts[1] ?? aliasParts[0]).split("::").pop()!.trim();
      if (exported && exported !== "self") {
        map.set(exported, { layer: firstSeg, stage: stageSeg });
      }
    }
  }
  return map;
}

function expandUsePaths(code: string): string[] {
  const paths: string[] = [];
  // Collect all `crate::...` and `super::...` inline paths
  const inlineRe = /\b((?:crate|super)(?:::[A-Za-z_][A-Za-z0-9_]*)+)/g;
  let m: RegExpExecArray | null;
  while ((m = inlineRe.exec(code)) !== null) {
    paths.push(m[1]);
  }
  // Also expand grouped `use crate::a::{b, c};` or `use super::{b, c};`
  const useRe = /\buse\s+((?:crate|super)(?:::[A-Za-z_][A-Za-z0-9_]*)*)::\{([^}]+)\}/g;
  while ((m = useRe.exec(code)) !== null) {
    const prefix = m[1];
    for (const item of m[2].split(",")) {
      const first = item.trim().split(/[:\s]/)[0];
      if (first && first !== "self") {
        paths.push(`${prefix}::${first}`);
      }
    }
  }
  return paths;
}

export type Sgl3dBoundaryReport = {
  layerEdges: Set<string>;
  violations: string[];
};

/// Checks SGL3D's AR-1 module-tree invariants on `srcRoot` (e.g. `crates/sgl-3d/src`):
/// 1. `content` never depends on `wgpu`.
/// 2. Layer dependencies strictly follow `content -> shading -> scene -> view -> stages -> renderer`.
/// 3. No stage (`stages::<A>`) reaches into another stage (`stages::<B>`).
export function checkSgl3dLayerBoundaries(srcRoot: string): Sgl3dBoundaryReport {
  const libFile = join(srcRoot, "lib.rs");
  const modules: ModuleNode[] = [];
  collectModules(srcRoot, libFile, [], true, modules);

  const rootNode = modules[0];
  const rootReexports = parseRootReexports(rootNode.cleanCode);

  const layerEdges = new Set<string>();
  const violations: string[] = [];

  for (const mod of modules) {
    if (mod.modPath.length === 0) continue;
    const fromLayer = mod.modPath[0];
    if (!(fromLayer in LAYER_RANK)) continue;
    const fromRank = LAYER_RANK[fromLayer];
    const fromStage = fromLayer === "stages" ? mod.modPath[1] : undefined;
    const relFile = relative(srcRoot, mod.filePath);

    if (fromLayer === "content" && /\bwgpu\b/.test(mod.cleanCode)) {
      violations.push(`${relFile}: content must not depend on wgpu (AR-1)`);
    }

    for (const rawPath of expandUsePaths(mod.cleanCode)) {
      const segs = rawPath.split("::");
      let resolved: string[] = [];
      if (segs[0] === "crate") {
        resolved = segs.slice(1);
      } else if (segs[0] === "super") {
        let up = 0;
        while (segs[up] === "super") up++;
        if (up <= mod.modPath.length) {
          resolved = [...mod.modPath.slice(0, mod.modPath.length - up), ...segs.slice(up)];
        }
      }
      if (resolved.length === 0) continue;

      let toLayer = resolved[0];
      let toStage = toLayer === "stages" ? resolved[1] : undefined;
      if (!(toLayer in LAYER_RANK)) {
        const reexp = rootReexports.get(toLayer);
        if (!reexp) continue;
        toLayer = reexp.layer;
        toStage = reexp.stage;
      }

      const toRank = LAYER_RANK[toLayer];
      layerEdges.add(`${fromLayer}->${toLayer}`);

      if (toRank > fromRank) {
        violations.push(`${relFile}: upward layer dependency ${fromLayer} -> ${toLayer} (${rawPath})`);
      } else if (
        fromLayer === "stages" &&
        toLayer === "stages" &&
        fromStage &&
        toStage &&
        fromStage !== toStage
      ) {
        violations.push(
          `${relFile}: cross-stage dependency stages::${fromStage} -> stages::${toStage} (${rawPath})`,
        );
      }
    }
  }

  return { layerEdges, violations };
}

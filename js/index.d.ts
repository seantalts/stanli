/// <reference lib="esnext.disposable" />

export interface CompileOptions {
  code: string;
  modelOnly?: boolean;
  signal?: AbortSignal;
  onProgress?: (status: string) => void;
}

export interface CompileResult {
  mir: string;
  warnings: string[];
  ms: { stanc: number };
}

export interface PathfinderInitOptions {
  numIterations?: number;
  numElboDraws?: number;
  historySize?: number;
  initRadius?: number;
}

export interface SampleOptions {
  code?: string;
  mir?: string;
  data?: string | Record<string, unknown>;
  modelOnly?: boolean;
  sampler?: "nuts" | "walnuts" | "pathfinder";
  seed?: number;
  chainId?: number;
  warmup?: number;
  samples?: number;
  delta?: number;
  maxError?: number;
  pathfinderInit?: PathfinderInitOptions | null;
  signal?: AbortSignal;
  onProgress?: (status: string) => void;
  onLive?: (msg: unknown) => void;
}

export interface SampleResult {
  names: string[];
  samples: number;
  generatedStart: number;
  columns: Record<string, Float64Array>;
  ms: { stanc: number; lower: number; sample: number; total: number };
  pathfinder: {
    path: Array<{ iter: number; lp: number }>;
    khat: number;
    selectedIter: number;
    selectedElbo: number;
    elapsedMs: number;
  } | null;
  sampler: "nuts" | "walnuts" | "pathfinder";
  maxDepth: number | null;
  samplerStats: Float64Array | null;
}

export interface Model {
  readonly mir: string;
  readonly dataJson: string;
  readonly seed: number;
  readonly disposed: boolean;
  sample(opts?: Omit<SampleOptions, "code" | "mir" | "data" | "modelOnly">):
      Promise<SampleResult>;
  free(): void;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface DiagnoseReport {
  text: string;
  failed: number;
  unavailable: number;
}

export interface PreloadOptions {
  chains?: number;
  onProgress?: (status: string) => void;
  signal?: AbortSignal;
}

export interface ConfigureOptions {
  maxWorkers?: number | null;
}

export interface Runtime {
  compile(opts: CompileOptions): Promise<CompileResult>;
  prepare(opts?: {
    code?: string;
    mir?: string;
    data?: string | Record<string, unknown>;
    modelOnly?: boolean;
    seed?: number;
    signal?: AbortSignal;
    onProgress?: (status: string) => void;
  }): Promise<Model>;
  sample(opts: SampleOptions): Promise<SampleResult>;
  diagnose(fits: SampleResult | SampleResult[],
           opts?: { signal?: AbortSignal }): Promise<string>;
  diagnoseReport(fits: SampleResult | SampleResult[],
                 opts?: { signal?: AbortSignal }): Promise<DiagnoseReport>;
  preload(opts?: PreloadOptions): Promise<unknown[]>;
  configure(opts?: ConfigureOptions): { maxWorkers: number };
  clearModels(): void;
  dispose(reason?: unknown): void;
}

export function createRuntime(opts?: ConfigureOptions): Runtime;
export function compile(opts: CompileOptions): Promise<CompileResult>;
export function prepare(opts?: {
  code?: string;
  mir?: string;
  data?: string | Record<string, unknown>;
  modelOnly?: boolean;
  seed?: number;
  signal?: AbortSignal;
  onProgress?: (status: string) => void;
}): Promise<Model>;
export function sample(opts: SampleOptions): Promise<SampleResult>;
export function diagnose(fits: SampleResult | SampleResult[],
                         opts?: { signal?: AbortSignal }): Promise<string>;
export function diagnoseReport(
  fits: SampleResult | SampleResult[],
  opts?: { signal?: AbortSignal },
): Promise<DiagnoseReport>;
export function preload(opts?: PreloadOptions): Promise<unknown[]>;
export function configure(opts?: ConfigureOptions): { maxWorkers: number };
export function clearModels(): void;
export function dispose(reason?: unknown): void;

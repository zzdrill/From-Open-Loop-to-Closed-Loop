import { spawn } from 'node:child_process';
import path from 'node:path';

const repositoryName = 'From-Open-Loop-to-Closed-Loop';
const env = {
  ...process.env,
  NEXT_PUBLIC_BASE_PATH:
    process.env.NEXT_PUBLIC_BASE_PATH || `/${repositoryName}`,
};
const nextBin = path.join(
  process.cwd(),
  'node_modules',
  'next',
  'dist',
  'bin',
  'next',
);

const build = spawn(process.execPath, [nextBin, 'build'], {
  env,
  stdio: 'inherit',
});

build.on('exit', (code) => process.exit(code ?? 1));

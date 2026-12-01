const fs = require('node:fs')
const path = require('node:path')
const { execFileSync } = require('node:child_process')
const root = path.join(__dirname, '..')
const python = process.argv[2] ?? 'python'
const run = (command, file) => execFileSync(command, [file], { cwd: root, stdio: 'inherit' })
run(process.execPath, 'mechanism-study.cjs')
run(process.execPath, 'journal-paper/sweep-telemetry.cjs')
run(python, 'plot-mechanism.py')
run(python, 'journal-paper/build-figures.py')
run(python, 'journal-paper/plot-sweep.py')
fs.copyFileSync(path.join(root, 'mechanism-evidence', 'paired-trajectory.pdf'),
  path.join(__dirname, 'paired-trajectory.pdf'))

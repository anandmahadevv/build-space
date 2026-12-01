const fs = require('node:fs')
const path = require('node:path')
require('./dist/physics.js')
const { createPilot, fly, random, baseline } = globalThis.Landing

const config = {
  fuelWeights: [0, .5, 1, 2, 4, 8],
  drift: [0, 2, 4, 6],
  loss: [0, .25, .5, .75],
  runs: 12,
  updates: 800,
  tests: 64,
  testStart: 40000,
  goal: .95,
  speedWeight: 12,
  tiltWeight: 14
}
const testSeeds = Array.from({ length: config.tests }, (_, index) => config.testStart + index)
const rows = ['pilot,fuel_weight,training_run,optimizer_seed,training_start,test_seed,drift_mps,thrust_loss,safe,fuel_pct,vertical_speed_mps,failure']
const mean = values => values.reduce((total, value) => total + value, 0) / values.length

function interval(values) {
  if (values.length === 1) return null
  const next = random(7219)
  const samples = Array.from({ length: 4000 }, () =>
    mean(values.map(() => values[Math.floor(next() * values.length)])))
  samples.sort((a, b) => a - b)
  return [samples[100], samples[3899]]
}

function evaluate(label, weight, policies) {
  const cells = []
  for (const loss of config.loss) {
    for (const drift of config.drift) {
      const stress = { drift, loss }
      const stats = []
      const allFuel = []
      const safeFuel = []
      const safeSpeed = []
      const failures = {}
      let replay = null
      for (const [run, entry] of policies.entries()) {
        let safe = 0
        for (const seed of testSeeds) {
          const result = fly(entry.policy, seed, { speed: 0, tilt: 0, fuel: 0 }, false, stress)
          allFuel.push(result.fuel)
          if (result.landed) {
            safe++
            safeFuel.push(result.fuel)
            safeSpeed.push(result.speed)
          } else {
            failures[result.failure] = (failures[result.failure] || 0) + 1
            replay ??= { run, seed, failure: result.failure }
          }
          rows.push([label, weight ?? '', run, entry.seed ?? '', entry.trainingStart ?? '',
            seed, drift, loss, Number(result.landed), result.fuel.toFixed(5),
            result.speed.toFixed(5), result.failure].join(','))
        }
        stats.push(safe / config.tests)
      }
      cells.push({ drift, loss, safe: mean(stats), ci: interval(stats), rates: stats, failures,
        fuel: mean(allFuel), safeFuel: safeFuel.length ? mean(safeFuel) : null,
        safeSpeed: safeSpeed.length ? mean(safeSpeed) : null,
        replay: replay ?? { run: 0, seed: testSeeds[0], failure: '' } })
    }
  }
  return { label, weight, policies, cells }
}

function train(weight) {
  return Array.from({ length: config.runs }, (_, run) => {
    const seed = 1801 + 997 * run
    const trainingStart = 2000 + 64 * run
    const pilot = createPilot(0, { seed, trainingStart,
      strategy: { speed: config.speedWeight, tilt: config.tiltWeight, fuel: weight } })
    for (let i = 0; i < config.updates; i++) pilot.train()
    return { seed, trainingStart, policy: pilot.policy }
  })
}

const arms = config.fuelWeights.map(weight => evaluate('Fuel ' + weight, weight, train(weight)))
arms.push(evaluate('Hand-tuned baseline', null, [{ policy: baseline() }]))
for (const arm of arms.slice(0, -1)) {
  arm.cells.forEach((cell, i) => {
    const reference = arms[0].cells[i].rates
    const differences = cell.rates.map((rate, j) => rate - reference[j])
    cell.delta = mean(differences)
    cell.deltaCI = interval(differences)
  })
}
const dir = path.join(__dirname, 'dist')
fs.writeFileSync(path.join(dir, 'trials.csv'), rows.join('\n') + '\n')
fs.writeFileSync(path.join(dir, 'study-data.js'), 'globalThis.StudyData = ' + JSON.stringify({ config, arms }) + '\n')
for (const arm of arms) {
  const nominal = arm.cells[0]
  const combined = arm.cells.at(-1)
  console.log(arm.label, 'nominal', nominal.safe.toFixed(3), nominal.fuel.toFixed(2),
    'combined', combined.safe.toFixed(3), combined.fuel.toFixed(2), combined.deltaCI)
}

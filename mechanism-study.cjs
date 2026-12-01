const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
require('./dist/physics.js')
require('./dist/study-data.js')

const root = path.join(__dirname, 'mechanism-evidence')
fs.mkdirSync(root, { recursive: true })
const strategy = { speed: 12, tilt: 14, fuel: 0 }
const comparison = JSON.parse(fs.readFileSync(path.join(__dirname, 'conference-evidence', 'primary-policies.json')))
const controllers = Object.fromEntries(comparison)
const weights = StudyData.arms.filter(arm => arm.weight !== null)
const conditions = {
  nominal: { drift: 0, loss: 0 },
  drift: { drift: 6, loss: 0 },
  early: { drift: 0, loss: .75 },
  late: { drift: 0, loss: .75, lossStart: 160 }
}
const trialRows = ['arm,run,seed,condition,safe,fuel,failure,timeout,pad,speed_x,speed_y,tilt,severity,braking_impulse_2s,side_impulse_2s,thrust_impulse_window']
const gainRows = ['weight,run,k_position,k_velocity,k_brake,v_descent,k_altitude,angle_limit,k_turn,k_damping']
for (const arm of weights) {
  arm.policies.forEach((entry, run) => gainRows.push([arm.weight, run, ...entry.policy].join(',')))
}

function swapped(target, donor, indices) {
  return target.map((value, index) => indices.includes(index) ? donor[index] : value)
}

function summarize(result, stress) {
  const frames = result.frames
  const last = frames.at(-1)
  const direction = Math.sign(frames[0].x || 1)
  const timeout = last.y > 0
  const violations = [Math.abs(last.x) / 6, Math.abs(last.vx) / 1.6, Math.abs(last.vy) / 2.7, Math.abs(last.angle) / .23]
  const severity = timeout ? Math.max(1, ...violations) : Math.max(0, ...violations.map(value => value - 1))
  let brake = 0
  let side = 0
  for (const frame of frames.slice(1, 41)) {
    const acceleration = direction * Math.sin(frame.angle) * frame.thrust
    brake += Math.max(0, -acceleration) * .05
    side -= acceleration * .05
  }
  const start = stress.lossStart ?? 24
  const command = frames.slice(start + 1, start + 41).reduce((sum, frame) => sum + frame.thrustCommand * .05, 0)
  return [Number(result.landed), result.fuel, result.failure, Number(timeout), ...violations.map(v => Number(v > 1)),
    severity, brake, side, command]
}

let example = null
for (const [run, low] of controllers.zero.entries()) {
  const high = controllers.fuel[run]
  const variants = {
    zero: low.policy,
    fuel: high.policy,
    'drift-trained': controllers['drift-trained'][run].policy,
    'lateral-swap': swapped(high.policy, low.policy, [0, 1, 5, 6, 7]),
    'vertical-swap': swapped(high.policy, low.policy, [2, 3, 4])
  }
  for (let seed = 61000; seed < 61160; seed++) {
    for (const [condition, stress] of Object.entries(conditions)) {
      const results = Object.fromEntries(Object.entries(variants).map(([arm, policy]) =>
        [arm, Landing.fly(policy, seed, strategy, true, stress)]))
      for (const [arm, result] of Object.entries(results)) {
        trialRows.push([arm, run, seed, condition, ...summarize(result, stress)].join(','))
      }
      if (condition === 'drift' && !example && results.zero.landed && !results.fuel.landed &&
          Object.values(variants).slice(0, 2).every(policy => Landing.fly(policy, seed, strategy, false, conditions.nominal).landed)) {
        example = { run, seed, cases: {} }
        for (const label of ['nominal', 'drift']) {
          example.cases[label] = Object.fromEntries(['zero', 'fuel'].map(arm =>
            [arm, Landing.fly(variants[arm], seed, strategy, true, conditions[label])]))
        }
      }
    }
  }
}
assert.equal(trialRows.length - 1, 5 * 12 * 160 * 4)
assert(example)
fs.writeFileSync(path.join(root, 'mechanism-trials.csv'), trialRows.join('\n') + '\n')
fs.writeFileSync(path.join(root, 'controller-parameters.csv'), gainRows.join('\n') + '\n')
fs.writeFileSync(path.join(root, 'trajectory-example.json'), JSON.stringify(example))
console.log('Wrote', trialRows.length - 1, 'paired flyouts and example seed', example.seed)

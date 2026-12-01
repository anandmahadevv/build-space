const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.join(__dirname, '..')
require('../dist/physics.js')
require('../dist/study-data.js')
const reference = new Map(JSON.parse(fs.readFileSync(
  path.join(root, 'conference-evidence', 'primary-policies.json'), 'utf8'
)))
const arms = StudyData.arms.filter(arm => arm.weight !== null)
  .map(arm => [String(arm.weight), arm.policies.map(entry => entry.policy)])
arms.push(['drift-trained', reference.get('drift-trained').map(entry => entry.policy)])
arms.push(['vertical-swap', reference.get('fuel').map((entry, run) => {
  const donor = reference.get('zero')[run].policy
  return entry.policy.map((value, i) => i >= 2 && i <= 4 ? donor[i] : value)
})])
const strategy = { speed: 12, tilt: 14, fuel: 0 }
const data = ['arm,run,seed,drift,safe,fuel,flight_seconds,thrust_0_2,thrust_2_6,braking_0_2,survived_6s']
const impulse = frames => frames.reduce((sum, frame) => sum + frame.thrust * .05, 0)
for (const [arm, policies] of arms) {
  for (const [run, policy] of policies.entries()) {
    for (const drift of [0, 6]) {
      for (let seed = 61000; seed < 61160; seed++) {
        const result = Landing.fly(policy, seed, strategy, true, { drift, loss: 0 })
        const direction = Math.sign(result.frames[0].x || 1)
        const first = result.frames.slice(1, 41)
        const middle = result.frames.slice(41, 121)
        const braking = first.reduce((sum, frame) =>
          sum + Math.max(0, -direction * Math.sin(frame.angle) * frame.thrust) * .05, 0)
        data.push([arm, run, seed, drift, Number(result.landed), result.fuel,
          (result.frames.length - 1) * .05, impulse(first), impulse(middle), braking,
          Number(result.frames.length >= 121)].join(','))
      }
    }
  }
}
assert.equal(data.length - 1, 8 * 12 * 160 * 2)
fs.writeFileSync(path.join(root, 'mechanism-evidence', 'sweep-telemetry.csv'), data.join('\n') + '\n')
console.log('Recorded', data.length - 1, 'paired telemetry rows.')

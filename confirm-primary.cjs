const fs = require('node:fs')
require('./dist/physics.js')
require('./dist/study-data.js')
const { config, arms } = StudyData
const strategy = { speed: config.speedWeight, tilt: config.tiltWeight, fuel: 8 }
const condition = Array.from({ length: 5 }, (_, i) => i * 1.5)
const rows = ['arm,run,seed,drift,loss,safe,fuel,failure,outward_speed_2s,outward_displacement_2s']
const alternatives = [
  ['zero', arms[0].policies],
  ['fuel', arms.find(arm => arm.weight === 8).policies]
]
const robust = alternatives[1][1].map(({ seed, trainingStart }) => {
  const trainingStress = Array.from({ length: 24 }, (_, i) => ({ drift: [0, 2, 4][Math.floor(i / 3) % 3], loss: 0 }))
  const pilot = Landing.createPilot(0, { seed, trainingStart, strategy, trainingStress })
  for (let i = 0; i < config.updates; i++) pilot.train()
  return { seed, trainingStart, policy: pilot.policy }
})
alternatives.push(['drift-trained', robust])
for (const [name, policies] of alternatives) {
  for (const [run, { policy }] of policies.entries()) {
    for (const drift of condition) {
      for (const loss of [0, .75]) {
        for (let seed = 61000; seed < 61160; seed++) {
          const result = Landing.fly(policy, seed, strategy, true, { drift, loss })
          const initial = result.frames[0]
          const atTwo = result.frames[Math.min(40, result.frames.length - 1)]
          const direction = Math.sign(initial.x)
          rows.push([name, run, seed, drift, loss, Number(result.landed), result.fuel.toFixed(6),
            result.failure, (direction * atTwo.vx).toFixed(6),
            (direction * (atTwo.x - initial.x)).toFixed(6)].join(','))
        }
      }
    }
  }
}
fs.mkdirSync('conference-evidence', { recursive: true })
fs.writeFileSync('conference-evidence/primary-confirmation.csv', rows.join('\n') + '\n')
fs.writeFileSync('conference-evidence/primary-policies.json', JSON.stringify(alternatives, null, 2))
console.log(`Completed ${rows.length - 1} primary confirmation trials.`)

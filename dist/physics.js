(function (global) {
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value))
  const dt = .05
  const initial = [.08, .32, 2.8, .5, 1.6, .45, 3, .8]
  const pilots = [
    { speed: 28, fuel: .32, tilt: 18 },
    { speed: 7, fuel: 2.4, tilt: 10 }
  ]

  function random(seed) {
    return () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      return seed / 4294967296
    }
  }

  function scenario(seed, stress) {
    const next = random(Math.imul(seed + 1, 2654435761))
    const state = {
      x: (next() - .5) * 110, y: 75 + next() * 45,
      vx: (next() - .5) * 12, vy: -2 - next() * 7,
      angle: (next() - .5) * .65, spin: 0, fuel: 100,
      wind: (next() - .5) * .4, thrust: 0
    }
    if (stress) state.vx += Math.sign(state.x || 1) * stress.drift
    return state
  }

  function fly(policy, seed, strategy, record = false, stress) {
    const s = scenario(seed, stress)
    const frames = record ? [{ ...s }] : null
    let shaping = 0
    let step = 0
    for (; step < 760 && s.y > 0; step++) {
      const [position, drift, brake, descent, altitude, maxTilt, turn, damping] = policy
      const desiredAngle = clamp(-position * s.x - drift * s.vx, -maxTilt, maxTilt)
      const torque = clamp((desiredAngle - s.angle) * turn - s.spin * damping, -2.8, 2.8)
      const desiredVy = -Math.sqrt(descent ** 2 + altitude * Math.max(0, s.y))
      const thrust = s.fuel > 0 ? clamp((1.62 + brake * (desiredVy - s.vy)) / Math.max(.4, Math.cos(s.angle)), 0, 7.8) : 0
      s.spin += torque * dt
      s.angle += s.spin * dt
      const lossStart = stress?.lossStart ?? 24
      const delivered = thrust * (stress && step >= lossStart && step < lossStart + 40 ? 1 - stress.loss : 1)
      s.vx += (Math.sin(s.angle) * delivered + s.wind) * dt
      s.vy += (Math.cos(s.angle) * delivered - 1.62) * dt
      s.x += s.vx * dt
      s.y += s.vy * dt
      s.fuel = Math.max(0, s.fuel - (thrust * .31 + Math.abs(torque) * .09) * dt)
      s.thrust = delivered
      shaping += (Math.abs(s.x) * .018 + Math.abs(s.angle) * .23) * dt
      if (frames) frames.push({ ...s, thrustCommand: thrust, steeringCommand: torque })
    }
    const speed = Math.abs(s.vy)
    const landed = s.y <= 0 && Math.abs(s.x) <= 6 && Math.abs(s.vx) < 1.6 &&
      speed < 2.7 && Math.abs(s.angle) < .23
    const fuel = 100 - s.fuel
    const score = (landed ? 100 : -100) - Math.abs(s.x) * 2 - Math.max(0, s.y) * 2 -
      Math.abs(s.vx) * 7 - speed * strategy.speed - Math.abs(s.angle) * strategy.tilt -
      fuel * strategy.fuel - shaping - step * dt * .06
    const failure = landed ? '' : s.y > 0 ? 'timeout' : Math.abs(s.x) > 6 ? 'missed pad'
      : Math.abs(s.vx) >= 1.6 ? 'lateral speed' : speed >= 2.7 ? 'vertical speed' : 'tilt'
    return { landed, speed, fuel, score, frames, failure }
  }

  function createPilot(index, experiment) {
    const strategy = experiment?.strategy ?? pilots[index]
    const next = random(experiment?.seed ?? (273 + index * 449))
    const trainingStart = experiment?.trainingStart ?? 0
    const score = policy => Array.from({ length: 24 }, (_, seed) =>
      fly(policy, trainingStart + seed, strategy, false, experiment?.trainingStress?.[seed]).score)
      .reduce((sum, value) => sum + value, 0) / 24
    let policy = initial.slice()
    let best = score(policy)
    let generation = 0
    const limits = [[.005,.3],[.05,2],[.2,8],[.1,4],[.1,5],[.1,.85],[.5,10],[.1,6]]
    const history = [policy]
    return {
      get generation() { return generation },
      get policy() { return policy.slice() },
      train() {
        const scale = .35 / Math.sqrt(1 + generation / 180) + .025
        const candidate = policy.map((value, i) => clamp(
          value * Math.exp((next() * 2 - 1) * scale), ...limits[i]
        ))
        const result = score(candidate)
        if (result > best) {
          best = result
          policy = candidate
        }
        generation++
        history.push(policy)
      },
      replay(seed, checkpoint) {
        return fly(history[checkpoint] ?? policy, seed, strategy, true)
      },
      evaluate() {
        const successes = []
        for (let seed = 10000; seed < 10100; seed++) {
          const result = fly(policy, seed, strategy)
          if (result.landed) successes.push(result)
        }
        const mean = key => successes.length
          ? successes.reduce((sum, item) => sum + item[key], 0) / successes.length
          : null
        return { count: successes.length, speed: mean('speed'), fuel: mean('fuel') }
      }
    }
  }

  global.Landing = { createPilot, random, fly, baseline: () => initial.slice() }
})(globalThis)

"""The Last Page: an original miniature for felt piano, orchestra and paper.

Run python score.py to synthesize the entire stereo soundtrack into score.wav.
Times are absolute film seconds. No instrument or impulse-response files needed.
"""

import wave

import numpy as np
from scipy import signal


SR = 48000
SECONDS = 60
TAU = 2 * np.pi


def clock(length):
    return np.arange(round(length * SR)) / SR


def curve(t, *points):
    return np.interp(t, points[::2], points[1::2])


def fade(t, duration):
    x = np.clip(t / duration, 0, 1)
    return x * x * (3 - 2 * x)


def phase(hz):
    return np.cumsum(hz) * (TAU / SR)


def unit(x):
    return x / max(1e-9, np.sqrt(np.mean(x * x)))


def hz(key):
    return 440 * 2 ** ((key - 69) / 12)


def filtered(x, low, high, order=2):
    sos = signal.butter(order, [low, high], btype="bandpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


class Studio:
    def __init__(self):
        self.rng = np.random.default_rng(550514)
        self.dry = np.zeros((2, SR * SECONDS), np.float32)
        self.send = np.zeros_like(self.dry)

    def noise(self, t, low, high):
        return unit(filtered(self.rng.standard_normal(t.size), low, high))

    def drift(self, t, rate):
        n = max(3, int(t[-1] * rate) + 2)
        return np.interp(t, np.arange(n) / rate, self.rng.standard_normal(n))

    def place(self, start, sound, pan=0, room=.2):
        first = round(start * SR)
        if first >= self.dry.shape[1]:
            return
        last = min(first + len(sound), self.dry.shape[1])
        section = slice(first, last)
        for channel, direction in enumerate((-1, 1)):
            out = sound[:last - first] * np.sqrt(1 + direction * pan)
            self.dry[channel, section] += out
            if room:
                self.send[channel, section] += out * room

    def hall(self):
        self.rng = np.random.default_rng(230314)
        t = clock(3.8)
        mono = self.send.mean(axis=0)
        for channel in range(2):
            impulse = np.zeros_like(t)
            for lo, hi, decay, level in (
                (70, 700, 3.3, .64), (600, 3500, 2.55, 1), (3200, 9500, 1.6, .63)
            ):
                impulse += self.noise(t, lo, hi) * np.exp(-6.91 * t / decay) * level
            impulse *= fade(t - .027, .066)
            impulse *= .51 / np.sqrt(np.sum(impulse ** 2))
            for delay, level in ((.019, .28), (.033, -.21), (.046, .23), (.077, .17)):
                impulse[int((delay + self.rng.uniform(-.005, .005)) * SR)] += level
            source = mono * .62 + self.send[channel] * .38
            reflections = signal.oaconvolve(source, impulse.astype(np.float32))
            self.dry[channel] += reflections[:len(mono)]

    def piano(self, start, key, velocity, hold):
        """Individually detuned unisons, dispersive partials, felt and key action."""
        f = hz(key)
        t = clock(hold + .52)
        strength = .119 * velocity
        pan = np.clip((key - 64) / 53, -.5, .5)
        stiffness = .00016 + .00045 * (f / 800) ** 2
        unisons = ((-.00074, .29), (.00021, .51), (.00102, .20)) if key > 52 else ((-.00062, .41), (.00042, .59))
        string_time = t + .000138 * velocity * (1 - np.exp(-t / .031))
        residual = .00025 * self.rng.normal(size=len(unisons))
        body = np.zeros_like(t)
        for harmonic in range(1, min(21, int(12000 / f))):
            freq = f * harmonic * np.sqrt(1 + stiffness * (harmonic ** 2 - 1))
            strike = np.sinc(harmonic / 8.65)
            energy = strike * harmonic ** (-.46) * np.exp(-(harmonic - 1) / (2.9 + 4 * velocity))
            energy *= self.rng.uniform(.83, 1.12)
            wavelet = np.zeros_like(t)
            angle = self.rng.uniform(-.33, .33)
            for i, (tuning, weight) in enumerate(unisons):
                wavelet += weight * np.sin(TAU * freq * (1 + tuning + residual[i]) * string_time + angle)
            lifetime = (2.65 - .48 * np.log2(f / 260)) / harmonic ** .73
            decay = .72 * np.exp(-t / lifetime) + .28 * np.exp(-6 * t / lifetime)
            body += wavelet * decay * energy
        damper = 1 - fade(t - hold, .5)
        self.place(start, strength * body * fade(t, .007) * damper, pan, .29)
        t = clock(.13)
        tap = self.noise(t, 80, 370) + .28 * self.noise(t, 1000, 5500)
        self.place(start, tap * strength * .24 * fade(t, .001) * np.exp(-41 * t), pan, .13)
        self.impact(start + .006, 93 + f * .053, strength * .16, pan, .161, .13)
        self.impact(start + hold, 154, strength * .058, pan, .19, .16)

    def desk(self, start, length, key, level, pan, voice="strings", attack=.19, swell=.52):
        """Render a section from independent bowed, lip or air-column oscillators."""
        f = hz(key)
        release = min(.42, length * .39)
        t = clock(length + release)
        env = fade(t, attack) * (1 - fade(t - length, release))
        env *= curve(t, 0, .88 - .54 * swell, length * .36, 1 - .36 * swell,
                     length * .83, 1, length, .9)
        bow = voice == "strings"
        count = 6 if bow else (3 if voice == "horn" else 2)
        n = np.arange(1, min(44, int(10500 / f)) + 1)
        partial = n * f
        if bow:
            resonance = (.68 + .59 * np.exp(-((partial - 540) / 260) ** 2)
                         + .82 * np.exp(-((partial - 2600) / 740) ** 2))
            spectrum = resonance * n ** (-.87) * np.exp(-partial / 6900)
        elif voice == "horn":
            spectrum = n ** (-.43) * np.exp(-(partial / 1210) ** 1.8)
        else:
            spectrum = n ** (-1.62) * np.exp(-partial / 4230)
        table_pos = TAU * np.arange(2049) / 2048
        for player in range(count):
            offset = self.rng.normal(0, .0045 if bow else .0025)
            cycles = self.rng.uniform(4.7, 6.4)
            vibrato = np.sin(TAU * cycles * t + self.rng.uniform(0, TAU) + self.drift(t, 3) * .45)
            vib = {"strings": .0078 * min(1, f / 165), "horn": .0016, "flute": .0031}[voice]
            detune = offset + .0019 * self.drift(t, 6) + vib * vibrato * fade(t, .31)
            detune -= self.rng.uniform(.002, .014) * np.exp(-t / .048)
            index = np.cumsum((1 + detune) * (f * 2048 / SR)) % 2048
            warm = np.zeros_like(table_pos)
            bright = np.zeros_like(table_pos)
            for k, energy in zip(n, spectrum):
                component = energy * self.rng.uniform(.74, 1.19) * np.sin(k * table_pos + self.rng.uniform(0, TAU))
                if k * f > 1300 or k >= 4:
                    bright += component
                else:
                    warm += component
            tone = .37 + .72 * env + .09 * self.drift(t, 8)
            grid = np.arange(2049)
            reed = np.interp(index, grid, warm) + tone * np.interp(index, grid, bright)
            reed *= (1 + .065 * self.drift(t, 14)) / np.sqrt(np.mean((warm + bright) ** 2))
            at = start + self.rng.uniform(0, .029)
            pos = pan + self.rng.uniform(-.25, .25)
            self.place(at, reed * env * (level / np.sqrt(count)), pos, .31)
        breath = self.noise(t, 1600, 5600) * (.023 + .14 * np.exp(-t / .086))
        self.place(start, breath * env * level, pan, .23)

    def chord(self, start, length, notes, volume, attack=.2, swell=.65):
        for note, pan, weight in zip(notes, (.15, .42, .06, -.35, -.55), (1, .76, .63, .62, .53)):
            self.desk(start, length, note, volume * weight, pan, attack=attack, swell=swell)

    def flourish(self, at, end, pitches, volume):
        for j, key in enumerate(pitches):
            start = at + (end - at) * (j / len(pitches)) ** .88
            t = clock(1.36)
            angle = TAU * hz(key) * t
            string = np.sin(angle) + .46 * np.sin(2.001 * angle) * np.exp(-t * 8)
            string += .31 * np.sin(3.002 * angle) * np.exp(-t * 12)
            string *= fade(t, .0027) * np.exp(-t * 4.35)
            self.place(start, string * volume, -.5 + j / len(pitches), .45)

    def drum(self, at, fundamental, amplitude, length=1.8):
        t = clock(length)
        strike = phase(fundamental * (1 + .126 * np.exp(-t * 29)))
        drum = np.zeros_like(t)
        for ratio, strength in ((.71, .33), (1, 1), (1.495, .62), (2.01, .32), (2.43, .15), (3.12, .1)):
            drum += strength * np.sin(ratio * strike) * np.exp(-t * (2.8 + ratio) / length)
        drum += self.noise(t, 90, 1700) * .48 * np.exp(-34 * t)
        self.place(at, amplitude * drum * fade(t, .004) * (1 - fade(t - length * .72, length * .28)), .07, .26)

    def shimmer(self, at, pre, tail, level):
        t = clock(pre + tail)
        for p in (-.69, .69):
            metal = self.noise(t, 4600, 14200) + .6 * self.noise(t, 830, 4100)
            env = fade(t, pre) ** 2 * np.exp(-5 * np.maximum(t - pre, 0) / tail)
            self.place(at - pre, level * metal * env, p, .19)

    def music(self):
        motif = ((-.54, 69, .63), (0, 76, .87), (.94, 74, .74), (1.48, 78, .91),
                 (2.53, 71, .76), (3.1, 73, .64), (3.92, 69, .71))
        for delay, key, vel in motif:
            self.piano(8 + delay, key, vel, 2.53)
        for at, key, vel, hold in (
            (8.01, 50, .47, 2.12), (8.08, 57, .32, 2.05), (8.14, 66, .29, 2.01),
            (10.49, 43, .42, 1.26), (10.56, 62, .33, 1.17), (11.87, 50, .35, 2.05),
            (12.03, 66, .29, 2.08), (13.32, 64, .41, 1.26), (14.24, 66, .57, 1.69),
            (14.88, 62, .42, 1.81), (16.84, 69, .48, 1.8), (17.28, 71, .56, 1.55),
            (17.86, 76, .46, 1.49), (55.2, 62, .61, 5.1)
        ):
            self.piano(at, key, vel, hold)
        self.chord(25.06, 3.6, (35, 42, 59), .021, .87, 1.15)
        self.chord(27.05, 3.96, (28, 40, 55, 66), .024, 1.2, 1.2)
        self.chord(28.55, 2.67, (30, 42, 49, 58, 67), .034, .51, 1.3)
        for i in range(8):
            self.desk(29.99 + .162 * i, .13, 61, .004 + i * .0018, -.51, attack=.057)
        chords = (
            (32, 2.1, (35, 47, 54, 62, 73), .031),
            (34.1, 1.55, (31, 43, 59, 62, 66), .033),
            (35.65, 1.65, (40, 47, 55, 62, 66), .034),
            (37.3, .9, (33, 45, 52, 62, 71), .036),
            (38.2, .8, (33, 45, 52, 61, 69), .037),
            (39, 2, (38, 50, 57, 66, 76), .046),
            (41, 1, (31, 43, 59, 62, 78), .036),
            (42, 1.26, (33, 45, 55, 64, 74), .034),
            (43.26, .74, (33, 45, 52, 61, 69), .033),
            (44, 2.5, (38, 50, 57, 62, 66), .047),
            (46.5, 1.5, (31, 43, 55, 62, 66), .046),
            (48, 1.5, (33, 45, 57, 62, 66), .055),
            (49.5, 1, (33, 45, 55, 61, 64), .043),
            (50.5, 1.35, (38, 50, 57, 66, 76), .048),
        )
        for at, length, keys, level in chords:
            self.chord(at, length, keys, level, min(length * .19, .32), .65 if at < 48 else .2)
        for at, end, keys in (
            (32, 34.1, (47, 54, 59, 54, 47, 54, 62, 59)),
            (34.1, 35.65, (43, 50, 55, 59, 55, 50)),
            (35.65, 37.3, (40, 47, 55, 59, 62, 55)),
            (37.3, 39, (45, 52, 57, 62, 61, 64))
        ):
            pulse = (end - at) / len(keys)
            for j, key in enumerate(keys):
                self.desk(at + j * pulse, .72 * pulse, key, .027 if j % 2 else .035,
                          .39, attack=.036, swell=.09)
        for at, duration, key, level in (
            (38.72, .28, 73, .018), (39, .95, 74, .032), (39.95, .52, 76, .031),
            (40.47, 1.04, 78, .041), (41.51, .49, 81, .033), (42, .87, 79, .032),
            (42.87, .38, 76, .024), (43.25, .28, 73, .019)
        ):
            self.desk(at, duration, key, level, -.53, attack=.122)
            self.desk(at, duration, key - 12, level * .48, .26, "flute", .112)
        for at, duration, key in (
            (32, 1.43, 54), (33.4, .67, 59), (34.1, 1.47, 62), (35.65, 1.5, 64),
            (37.3, 1.62, 61), (39, 1.06, 66), (40.06, .94, 69), (41, 1, 71),
            (42, 1.26, 69), (43.26, .72, 64), (44, 2.12, 57), (46.51, 1.35, 59),
            (48, 1.46, 66), (49.5, .98, 64), (50.5, 1.25, 62)
        ):
            self.desk(at, duration, key, .026 if at < 39 else .036, .18, "horn")
        melody = motif[:-1] + ((4, 81, 1), (5.18, 78, .77), (5.54, 76, .85), (6.5, 74, .84))
        for i, (delay, key, vel) in enumerate(melody):
            duration = melody[i + 1][0] - delay if i + 1 < len(melody) else 1.36
            at = 44 + delay
            self.piano(at, key, vel * 1.23, duration + .42)
            self.piano(at + .013, key - 12, vel * .76, duration + .36)
            self.desk(at, duration, key, vel * .052, -.37, "strings", .114, .36)
            self.desk(at, duration, key - 12, vel * .034, -.09, "horn", .125, .32)
            self.desk(at, duration, key, vel * .018, .41, "flute", .105)
        for at, end, notes, level in (
            (32.2, 34.1, (54, 59, 62, 66, 71, 73, 74, 78), .032),
            (34.18, 35.66, (55, 62, 66, 69, 71, 74, 78, 81), .035),
            (35.71, 37.3, (52, 59, 62, 66, 67, 71, 74, 78), .032),
            (37.52, 39, (45, 52, 57, 61, 64, 69, 73, 76, 81, 85, 88, 93), .049),
            (42.74, 44, (52, 57, 61, 64, 69, 73, 76, 81, 85, 88), .043),
            (46.61, 48, (47, 50, 55, 59, 62, 66, 69, 71, 74, 78, 81, 83), .047),
            (48.62, 49.85, (90, 86, 81, 78, 76, 74, 73, 69, 64), .034)
        ):
            self.flourish(at, end, notes, level)
        for at, key, volume in (
            (32, 35, .18), (33.73, 35, .079), (34.1, 31, .135), (35.65, 40, .092),
            (37.3, 33, .17), (38.46, 33, .079), (38.77, 33, .088), (39, 38, .175),
            (42, 33, .12), (43.5, 33, .085), (44, 38, .152), (46.5, 31, .129),
            (47.59, 33, .096), (48, 38, .19), (50.5, 38, .11)
        ):
            self.drum(at, hz(key), volume)
        for cue in ((37.3, .98, 1.39, .009), (39, 1.38, 3, .016),
                    (44, 1.38, 2.5, .014), (48, 1.51, 3.1, .021)):
            self.shimmer(*cue)

    def wind(self, start, length, level, rise, fall):
        t = clock(length)
        env = fade(t, rise) * fade(length - t, fall)
        for pan in (-.79, .79):
            swirl = np.clip(.89 + self.drift(t, .61) * .32 + self.drift(t, 4) * .06, .21, 1.76)
            body = self.noise(t, 45, 216)
            reeds = self.noise(t, 375, 840) * .31 + self.noise(t, 1720, 4300) * .09
            whistle = self.noise(t, 292, 310) * .29 * self.drift(t, .93)
            self.place(start, level * env * swirl * (body + swirl * reeds + whistle), pan, .025)

    def gust(self, start, length, crest, level, pan=0, bass=1, treble=1):
        t = clock(length)
        env = fade(t, crest) * fade(length - t, length - crest)
        air = self.noise(t, 47, 168) * bass + .59 * self.noise(t, 187, 940)
        air += .26 * self.noise(t, 1200, 5700) * treble * env
        self.place(start, level * env * (1 + self.drift(t, 15) * .082) * air, pan, .115)

    def impact(self, at, pitch, level, pan=0, tail=.31, grain=.21):
        t = clock(tail)
        p = phase(pitch * (1 + .24 * np.exp(-120 * t)))
        body = np.sin(p) + .64 * np.sin(p * 1.67) + .35 * np.sin(p * 2.86)
        body *= np.exp(-7.2 * t / tail)
        body += grain * self.noise(t, 490, 5070) * np.exp(-41 * t / tail)
        self.place(at, level * fade(t, .0017) * body, pan, .25)

    def paw(self, at, level, pan):
        self.impact(at, self.rng.uniform(128, 160), level, pan, grain=.42)
        self.gust(at - .052, .146, .059, level * .43, pan, .21, 1.33)
        self.impact(at + .032, self.rng.uniform(420, 740), level * .18, pan, .07, .87)

    def fox(self):
        for j, at in enumerate((7.45, 7.68, 8.07, 8.28, 8.68, 8.92, 9.34, 9.59, 10.06, 10.32, 10.86)):
            self.paw(at, .033 if j % 2 else .051, -.67 + j * .053)
        self.impact(11.7, 179, .073, -.03)
        self.impact(11.758, 308, .041, -.03)
        self.paper(11.58, .41, .018, -.1)
        for at, pan in ((14.43, -.3), (14.89, .27), (16.6, .12)):
            self.gust(at - .036, .118, .05, .016, pan, .17, 1.8)
        for at, length, volume in ((15.57, .175, .032), (15.82, .27, .019)):
            t = clock(length)
            inhale = .54 * self.noise(t, 810, 1500) + self.noise(t, 1800, 3900)
            inhale *= fade(t, .082) * fade(length - t, length * .53)
            self.place(at, inhale * volume * (.93 + .09 * self.drift(t, 70)), .06, .085)
        self.gust(18.53, .49, .19, .035, -.37)
        self.paw(18.7, .062, -.46)
        self.paw(19.15, .085, .1)
        self.paw(19.205, .041, .18)
        self.paper(19.14, .36, .022, .17)
        self.paw(20, .055, .06)
        self.paper(19.97, .22, .014, .06)
        self.paw(55.1, .04, -.06)
        self.paper(55.077, .16, .014, -.08)
        self.gust(58.14, .37, .17, .007, -.41, .41)

    def lantern(self):
        t = clock(12.82)
        flame = self.noise(t, 100, 310) + .42 * self.noise(t, 800, 2200)
        env = curve(t, 0, 0, 1.2, .0018, 6.8, .0037, 8, .0041, 12, .0023, 12.82, 0)
        self.place(7, env * flame * (1 + .27 * self.drift(t, 19)), -.18, .08)
        for at in self.rng.uniform(8.27, 18, 39):
            self.impact(at, self.rng.uniform(930, 2950), self.rng.uniform(.002, .008),
                        -.2, self.rng.uniform(.013, .057), .92)
        self.gust(28.49, 1.18, .28, .029, -.24, .62, .64)

    def paper(self, at, length, volume, pan):
        t = clock(length)
        speed = self.rng.uniform(5, 15)
        beating = phase(speed * (1.4 - .72 * (t / length) + .099 * self.drift(t, 24)))
        bend = (.5 + .5 * np.cos(beating)) ** 3
        snap = .14 + bend + .17 * np.maximum(0, self.drift(t, 89))
        edge = self.noise(t, 1700, 6850) * .52 + self.noise(t, 430, 1900)
        edge += self.noise(t, 120, 345) * .68
        env = fade(t, .019) * fade(length - t, length * .53)
        self.place(at, edge * snap * volume * env, pan, .14)

    def crease(self, at, length, level, pan, sweep=0):
        """A traveling bend releases a scatter of small, resonant folds."""
        t = clock(length)
        peaks = np.zeros_like(t)
        for impulse in self.rng.integers(0, len(t), int(length * 280)):
            peaks[impulse] = self.rng.standard_normal() ** 3
        fibers = np.zeros_like(t)
        for pitch, weight in ((630, .9), (1380, .73), (2650, .5), (4950, .3)):
            pitch *= self.rng.uniform(.79, 1.25)
            fibers += weight * unit(filtered(peaks, pitch * .9, pitch * 1.1))
        env = fade(t, length * .28) * fade(length - t, length * .61)
        flap = unit(filtered(peaks, 180, 420)) * env ** 4
        curls = .53 * np.tanh(flap) + np.tanh(fibers * 1.4) * env
        self.place(at, curls * level, pan + sweep * (t / length - .5), .18)

    def close_paper(self):
        for cue in (
            (11.6, .18, .013, -.15), (19.15, .21, .015, .05),
            (23.53, .36, .033, -.12), (23.94, .13, .024, .1), (24.16, .11, .02, .24),
            (25.09, .35, .018, -.35), (27.02, .53, .021, .52),
            (32, .24, .114, -.22, .91), (32.22, .34, .08, .23, -1.32),
            (32.67, .41, .059, .08, 1.71), (33.22, .28, .053, .0, 1.36),
            (34.08, .36, .068, -.17, 1.33), (34.75, .4, .066, .18, -1.52),
            (35.38, .3, .055, -.09, 1.55), (35.94, .32, .063, .09, -1.45),
            (36.79, .27, .058, .06, 1.59), (44.13, .54, .042, -.15, 1.13),
            (44.84, .37, .045, .12, -1.28), (45.71, .38, .052, .1, 1.62),
            (46.5, .42, .041, -.17, -1.21), (47.21, .36, .032, .09, 1.36),
            (47.95, .39, .086, -.1, -1.5), (48.16, .44, .084, .14, 1.51),
            (49.27, .5, .071, .05, 1.71), (50.57, .46, .057, .13, 1.5),
            (52.49, .49, .024, -.17, .75), (53.35, .28, .021, .04, -.28),
            (53.49, .092, .023, -.11), (55.09, .13, .012, -.06)
        ):
            self.crease(*cue)

    def ink(self, at, length, level):
        t = clock(.157)
        droplet = np.sin(phase(411 + 850 * (1 - np.exp(-30 * t))))
        self.place(at, level * droplet * fade(t, .002) * np.exp(-38 * t), -.08, .39)
        t = clock(length)
        pressure = curve(t / length, 0, 0, .09, .92, .21, .55, .28, .87, .38, .11,
                         .49, .83, .61, .39, .66, .82, .74, .13, .87, .97, 1, 0)
        fibrous = np.abs(self.drift(t, 275)) * .42 + .45
        brush = self.noise(t, 1030, 2840) * .33 + self.noise(t, 3300, 7360) * .18
        brush += .25 * self.noise(t, 245, 620)
        self.place(at, level * pressure * brush * fibrous, t / length * .58 - .3, .105)

    def small_bird(self):
        self.ink(21.1, 1.8, .041)
        self.paper(23.06, .32, .018, .06)
        self.paper(23.57, .58, .047, -.13)
        self.gust(23.52, .75, .22, .016, -.15, .21, 1.75)
        for j, at in enumerate((23.89, 24.13, 24.32, 24.54, 24.76)):
            self.paper(at, .165, .026 - .002 * j, -.04 + j * .17)
        t = clock(.31)
        chirp = np.sin(phase(curve(t, 0, 1140, .09, 1980, .17, 1730, .31, 2490)))
        self.place(23.71, .015 * chirp * fade(t, .038) * fade(.31 - t, .25), .15, .41)

    def creak(self, at, length, pitch, level, pan):
        t = clock(length)
        movement = np.clip(.69 + .22 * self.drift(t, 2.9), .08, 1)
        strain = pitch * (.76 + .62 * t / length + .057 * self.drift(t, 4.6))
        angle = phase(strain * (1 + .017 * self.drift(t, 307)))
        groan = np.sin(angle) + .59 * np.sin(angle * 2) + .29 * np.sin(angle * 4.1)
        friction = self.noise(t, 246, 610) + .32 * self.noise(t, 822, 2110)
        slip = (.5 + .5 * np.sin(phase(movement * 47))) ** 4
        grain = friction * slip * .72 + groan * (.39 + slip * .7)
        self.place(at, grain * level * movement * fade(t, .19) * fade(length - t, .28), pan, .29)

    def tremor(self):
        self.creak(25, 1.74, 187, .04, -.36)
        self.creak(26.65, 4.78, 65, .075, .21)
        self.creak(27.13, 3.06, 109, .041, .43)
        self.creak(29.52, 1.84, 301, .021, -.58)
        for at, count, pan in ((25, 5, -.32), (27, 16, .43), (28.5, 14, -.51), (30, 22, .33)):
            for j in range(count):
                start = at + j * self.rng.uniform(.031, .05)
                self.impact(start, self.rng.uniform(85, 299), self.rng.uniform(.013, .051),
                            pan + self.rng.uniform(-.29, .29), self.rng.uniform(.12, .41), .55)
            self.paper(at, .52, .019, pan)
        for at in (26.2, 27.43, 28.98, 30.33):
            t = clock(.93)
            sand = np.maximum(0, self.drift(t, 350) + .43) * self.noise(t, 3000, 9200)
            self.place(at, .008 * sand * fade(t, .14) * fade(.93 - t, .56), self.rng.uniform(-.74, .74), .14)

    def pressure(self, at, level):
        t = clock(2.03)
        angle = phase(35 + 71 * np.exp(-t * 7.6))
        shock = np.sin(angle) + .34 * np.sin(2 * angle) + .09 * np.sin(3 * angle)
        self.place(at, level * shock * fade(t, .012) * np.exp(-2.82 * t), 0, .14)

    def flock(self):
        self.pressure(32, .24)
        self.gust(32, 2.77, .068, .088, -.12, .95, .81)
        for at in self.rng.uniform(32, 32.26, 28):
            self.impact(at, self.rng.uniform(75, 290), self.rng.uniform(.025, .068),
                        self.rng.uniform(-.9, .9), .27, .71)
        for start, length, count, level in ((32, 1.5, 98, .021), (33.6, 4.46, 129, .013),
                                            (44, 3.58, 107, .009), (48, 2.6, 79, .013)):
            for at in self.rng.uniform(start, start + length, count):
                self.paper(at, self.rng.uniform(.13, .61), self.rng.uniform(.4, 1.5) * level,
                           self.rng.uniform(-.83, .83))
        for j in range(6):
            self.gust(33.87 + .51 * j, 1.28, .48, .039, .77 * (-1) ** j)
        self.creak(36.85, .76, 259, .062, -.21)
        self.impact(37.3, 93, .18, -.31, .64, .86)
        self.impact(37.377, 116, .175, .37, .59, .91)
        for j in range(2):
            t = clock(1.53)
            bronze = np.zeros_like(t)
            for h in (216, 402, 728, 1166, 1607, 2594, 3330):
                bronze += np.sin(TAU * h * (1 + j * .047) * t) * np.exp(-t * (3.7 + h / 412))
            self.place(37.3 + .077 * j, bronze * .021 * fade(t, .003), -.45 + j * .9, .26)
        self.gust(37.3, 1.53, .09, .071, .17)
        self.pressure(37.3, .147)
        self.wind(37.57, 14.85, .014, .99, .84)
        self.gust(41.73, 1.61, .37, .057, 0, 1.19)
        self.pressure(42, .114)
        self.gust(45.52, 2.46, 1.8, .043, -.23)
        self.gust(47.51, 1.96, .57, .082, .12, 1.25, .59)
        self.pressure(48, .29)
        for pan in (-.63, .63):
            self.gust(48, 1.27, .095, .082, pan, 1.2, 1.25)
            self.paper(48.02, .64, .067, pan)
        for j in range(5):
            self.gust(48.82 + .35 * j, 1.38, .61, .039, -.84 + .42 * j)
        self.gust(50.74, 1.22, .43, .045, .76)

    def effects(self):
        self.rng = np.random.default_rng(117501)
        self.wind(0, 7.46, .0092, 1.17, .72)
        self.gust(1.1, 4.1, 2.6, .0045, .21, .08, 1.95)
        self.wind(6.94, 24.45, .0027, .82, .44)
        self.fox()
        self.lantern()
        self.small_bird()
        self.tremor()
        self.flock()
        self.wind(52, 8, .0059, .32, 1.75)
        self.paper(52.08, .77, .013, .51)
        self.paper(52.35, .75, .019, -.38)
        self.paper(52.89, .75, .024, .31)
        self.paper(53.47, .33, .034, .02)
        self.impact(53.5, 324, .019, -.12, .23, .69)
        self.ink(55.2, 1.55, .027)
        self.impact(57, 133, .057, .12, .19, .63)
        self.impact(57.013, 362, .019, .12, .086, .8)
        self.close_paper()

    def master(self):
        self.hall()
        t = clock(SECONDS)
        cuts = curve(t, 0, 1, 20.16, 1, 20.28, .05, 21.03, .05, 21.1, 1,
                     31.3, 1, 31.4, 0, 31.997, 0, 32, 1, 51.84, 1, 52.22, .14,
                     52.4, .14, 53.11, 1)
        mix = filtered(self.dry, 28, 17400, 2) * cuts * fade(SECONDS - t, 1.37)
        sides = filtered(mix[0] - mix[1], 135, 12900)
        mix[0] += .126 * sides
        mix[1] -= .126 * sides
        mix = .884 * np.tanh(mix * 1.42)
        dither = self.rng.random(mix.shape) - self.rng.random(mix.shape)
        return np.rint(mix.T * 32767 + dither.T).astype("<i2")


def render(path="score.wav"):
    studio = Studio()
    studio.music()
    studio.effects()
    samples = studio.master()
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, SR, SR * SECONDS, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())


if __name__ == "__main__":
    render()

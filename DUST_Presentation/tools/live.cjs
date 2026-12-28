// Full-speed live dress rehearsal, including sound playback checks and chapter navigation.
process.argv.push('--realtime');
require('./stress.cjs');

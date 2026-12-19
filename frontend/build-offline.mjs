import { build } from 'esbuild';
await build({entryPoints:['src/offline.js'],bundle:true,format:'iife',platform:'browser',minify:true,
  outfile:'dist/offline-viewer.js',legalComments:'eof',target:['es2020']});

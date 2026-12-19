import { readFile,writeFile } from 'node:fs/promises';
import validator from 'gltf-validator';
const path=process.argv[2];
if(!path)throw new Error('Pass the path of a .glb file');
const result=await validator.validateBytes(new Uint8Array(await readFile(path)),{uri:path});
console.log(JSON.stringify(result.issues,null,2));
if(process.argv[3])await writeFile(process.argv[3],JSON.stringify(result,null,2));
if(result.issues.numErrors)process.exitCode=1;

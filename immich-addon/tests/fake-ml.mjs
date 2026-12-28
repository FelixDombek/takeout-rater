// Stands in for Immich's machine learning server: a picture's embedding is its average color, a text's that of the word.
import { createServer } from 'node:http';
import { createRequire } from 'node:module';

const sharp = createRequire('/usr/src/app/server/')('sharp');
const COLORS = { red: [1, 0, 0], green: [0, 1, 0], blue: [0, 0, 1] };

const embed = (color) => JSON.stringify([...color, ...Array(509).fill(0.001)]);

const predict = async (form) => {
  const entries = JSON.parse(form.get('entries'));
  if (!entries.clip) {
    const nothing = { text: [], box: [], boxScore: [], textScore: [] };
    return { imageHeight: 1, imageWidth: 1, 'facial-recognition': [], ocr: nothing };
  }
  if (entries.clip.textual) {
    return { clip: embed(COLORS[form.get('text')]) };
  }
  const image = Buffer.from(await form.get('image').arrayBuffer());
  const { channels } = await sharp(image).stats();
  return { clip: embed(channels.slice(0, 3).map(({ mean }) => mean / 255)), imageHeight: 1, imageWidth: 1 };
};

createServer(async (request, response) => {
  if (request.url === '/ping') {
    return response.end('pong');
  }
  try {
    const body = Buffer.concat(await request.toArray());
    const form = await new Response(body, { headers: { 'Content-Type': request.headers['content-type'] } }).formData();
    response.setHeader('Content-Type', 'application/json').end(JSON.stringify(await predict(form)));
  } catch (error) {
    console.error(error);
    response.writeHead(500).end();
  }
}).listen(3003);

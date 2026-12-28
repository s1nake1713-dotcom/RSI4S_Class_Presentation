// Compare the exported browser predictor against synthetic sklearn predictions.
const fs = require('node:fs')
const path = require('node:path')
require('./predict.js')
const folder = process.argv[2] || '.local/delivery'
const qa = JSON.parse(fs.readFileSync(path.join(folder, 'qa.json'), 'utf8'))
const html = fs.readFileSync(path.join(folder, 'MAT_05.html'), 'utf8')
const data = JSON.parse(html.split('<script id="payload" type="application/json">')[1].split('</script>')[0])
const predict = makePredictor(data.model)
const diff = qa.recipes.map((r, i) => Math.abs(predict(r) - qa.predictions[i]))
const max = Math.max(...diff)
console.log({ recipes: diff.length, max })
if (!diff.length || !(max < 1e-10)) process.exitCode = 1

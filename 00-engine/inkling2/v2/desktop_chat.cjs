// Drive the actual packaged renderer on the private X display.
const {createRequire}=require('node:module')
const local=createRequire(process.cwd()+'/package.json')
const {_electron}=local('@playwright/test')
const fs=require('node:fs')
const folder=process.argv[2]
const live=process.argv[3]==='live'
const nonce=require('node:crypto').randomInt(100000,1000000)
async function screen(page){
  const png=await page.screenshot()
  console.log('SUBSTRATE_SCREEN '+png.toString('base64'))
}
async function interact(page,editor){
  const lines=require('node:readline').createInterface({input:process.stdin,terminal:false})
  await screen(page)
  for await(const line of lines){
    const {message}=JSON.parse(line)
    if(message){
      if((await editor.evaluate(el=>el.value || el.innerText || '')).trim()){
        console.log('Composer contains unsent text. Wait for the current turn.')
      }else{
        await editor.click({timeout:5000})
        await page.keyboard.insertText(message)
        await sleep(500)
        await page.keyboard.press('Enter')
        await sleep(2500)
      }
    }
    await screen(page)
  }
}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms))
async function run(){
  const app=await _electron.launch({executablePath:local('electron'),args:['.','--disable-gpu'],
    chromiumSandbox:true,timeout:90000})
  let page
  try {
    let editor
    for(let i=0;i<120&&!editor;i++){
      await sleep(2000)
      for(const w of app.windows()){
        if(w.isClosed()) continue
        page=w
        if(await w.getByText('Loading the desktop app',{exact:false}).first().isVisible()) continue
        if(await w.locator('[data-splash="first-time"],[data-splash="rename"]').first().isVisible()
          || await w.getByText('Welcome to Hermes',{exact:true}).first().isVisible()){
          await w.keyboard.press('Escape')
          continue
        }
        const dismiss=w.getByText(/^(skip setup|no thanks|skip for now)$/i).first()
        if(await dismiss.isVisible()){await dismiss.click({timeout:3000}).catch(()=>{});continue}
        const field=w.locator('[contenteditable="true"]:visible').first()
        if(await field.isVisible() && await field.isEditable() &&
           await field.click({trial:true,timeout:1000}).then(()=>true,()=>false)){editor=field;break}
        if(i%10===0 && process.env.GITHUB_ACTIONS){
          console.log((await w.locator('body').innerText()).slice(-700))
          console.log(await w.locator('textarea,[contenteditable],[role=textbox]').evaluateAll(nodes=>nodes.map(n=>n.outerHTML.slice(0,200))))
        }
      }
    }
    if(!editor) throw Error('Desktop chat composer missing')
    await sleep(2500)
    await page.screenshot({path:folder+'/before.png'})
    const expected=live?'SUBSTRATE ONLINE '+nonce:'SUBSTRATE ONLINE'
    const prompt=live?'SUBSTRATE CHECK. Do not use tools. Reply with only three space-separated words: SUBSTRATE, then ONLINE, then the number '+nonce+'.':fs.readFileSync(folder+'/prompt.txt','utf8')
    await editor.click({timeout:5000})
    await page.keyboard.insertText(prompt)
    await sleep(500)
    await page.keyboard.press('Enter')
    console.log('Desktop prompt submitted')
    await page.getByText(expected,{exact:false}).first().waitFor({timeout:180000})
    await sleep(1000)
    await page.screenshot({path:folder+'/after.png'})
    console.log('Desktop rendered',expected)
    if(live) await interact(page,editor)
  }catch(e){
    if(page&&!page.isClosed()){
      if(!live || process.env.GITHUB_ACTIONS) console.error((await page.locator('body').innerText()).slice(-1400))
      await page.screenshot({path:folder+'/after.png'})
    }
    throw e
  }finally{await app.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})

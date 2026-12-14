// Drive the actual packaged renderer on the private X display.
const {createRequire}=require('node:module')
const local=createRequire(process.cwd()+'/package.json')
const {_electron}=local('@playwright/test')
const fs=require('node:fs')
const folder=process.argv[2]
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
        const dismiss=w.getByRole('button',{name:/^(skip setup|no thanks|skip for now)$/i}).first()
        if(await dismiss.isVisible()){await dismiss.click({timeout:3000});continue}
        const field=w.locator('[contenteditable="true"]:visible, textarea:visible').last()
        if(await field.isVisible() && await field.isEditable()){editor=field;break}
      }
    }
    if(!editor) throw Error('Desktop chat composer missing')
    await sleep(2500)
    await page.screenshot({path:folder+'/before.png'})
    const prompt=fs.readFileSync(folder+'/prompt.txt','utf8')
    await editor.click({timeout:5000})
    await page.keyboard.insertText(prompt)
    await page.keyboard.press('Enter')
    console.log('Desktop prompt submitted')
    await page.getByText('SUBSTRATE ONLINE',{exact:false}).first().waitFor({timeout:180000})
    await sleep(1000)
    await page.screenshot({path:folder+'/after.png'})
    console.log('Desktop rendered SUBSTRATE ONLINE')
  }catch(e){
    if(page&&!page.isClosed()){
      console.error((await page.locator('body').innerText()).slice(-1400))
      await page.screenshot({path:folder+'/after.png'})
    }
    throw e
  }finally{await app.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})

from pathlib import Path
import tempfile,io,sys,os,json,csv,time,statistics as st,platform,shutil,subprocess
import torch,torchvision,compressai,PIL,numpy as np
from PIL import Image
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path.cwd()/'src'))
from codec.inference import load_codec,encode_image,decode_image,image_metrics,HEADER
from evaluation.metrics import calculate_ms_ssim
root,images,out=map(Path,sys.argv[1:])
f=Path(tempfile.mkdtemp(prefix='LIC_v2_',dir=out))
f.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.set_grad_enabled(False)
assert torch.cuda.is_available(),'GPU required'
meta=dict(cpu=next((x for x in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in x),'unknown'),gpu=torch.cuda.get_device_name(),torch=torch.__version__,vision=torchvision.__version__,cuda=torch.version.cuda,pillow=PIL.__version__,compressai=compressai.__version__,python=platform.python_version(),threads=torch.get_num_threads(),repeats=3,warmups=2,revision='51c0863',errors=[])
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
meta['cuda_path']='Hybrid: g_a and g_s on CUDA, hyperprior and entropy on CPU'
print(meta)
ref=json.loads((root/'reference.json').read_text())
class Accelerated(torch.nn.Module):
 def __init__(self,net):
  super().__init__()
  self.net=net.cuda()
 def forward(self,x):
  return self.net(x.contiguous().cuda()).cpu().contiguous()
def check(values,expected):
 return all(np.isfinite(v) and abs(v-e)<=tol for v,e,tol in zip(values,expected,(.001,.05,.001)))

ims={p.name:Image.open(p).convert('RGB') for p in sorted(images.glob('kodim*.png'))}
assert len(ims)==24
sample=next(iter(ims.values()))
def write(name,rows):
 if rows:
  with (f/name).open('w',newline='') as h:
   w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def profile(model,k):
 params=list(model.parameters())
 b=io.BytesIO();torch.save(model.state_dict(),b)
 result=dict(model=k,trainable=sum(p.numel() for p in params if p.requires_grad),parameters=sum(p.numel() for p in params),weights_MB=sum(p.numel()*p.element_size() for p in params)/1e6,state_with_tables_MB=b.tell()/1e6)
 counts=[]
 def hook(m,x,y):
  if isinstance(m,torch.nn.ConvTranspose2d): v=x[0].numel()*m.out_channels*np.prod(m.kernel_size)//m.groups
  elif isinstance(m,torch.nn.Conv2d): v=y.numel()*m.in_channels*np.prod(m.kernel_size)//m.groups
  else:v=y.numel()*y.shape[1]
  counts.append(int(v))
 handles=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)) or type(m).__name__=='GDN']
 try:
  data=encode_image(model,sample)
  result['encode_MAC_per_pixel']=sum(counts)/np.prod(sample.size)
  counts.clear();decode_image(model,data)
  result['decode_MAC_per_pixel']=sum(counts)/np.prod(sample.size)
 finally:
  for h in handles:h.remove()
 return result
def runone(k,dev,codec):
 gpu=dev=='CUDA'
 def sync():
  if gpu:torch.cuda.synchronize()
 def enc(im):
  if not isinstance(codec,int):return encode_image(codec,im)
  if gpu:
   x=torch.from_numpy(np.array(im)).permute(2,0,1).contiguous().cuda()
   return torchvision.io.encode_jpeg(x,quality=codec).cpu().numpy().tobytes()
  b=io.BytesIO();im.save(b,'JPEG',quality=codec,subsampling=2);return b.getvalue()
 def dec(data):
  if not isinstance(codec,int):return decode_image(codec,data)
  if gpu:
   x=torchvision.io.decode_jpeg(torch.frombuffer(bytearray(data),dtype=torch.uint8),mode='RGB',device='cuda')
   assert x.is_cuda
   return Image.fromarray(x.permute(1,2,0).contiguous().cpu().numpy())
  with Image.open(io.BytesIO(data)) as im:return im.convert('RGB')
 for im in [sample,next((v for v in ims.values() if v.size!=sample.size),sample)]:dec(enc(im));sync()
 rows=[]
 for name,im in ims.items():
  for rep in range(3):
   sync();t=time.perf_counter();data=enc(im);sync();mid=time.perf_counter();y=dec(data);sync();stop=time.perf_counter()
   if rep==0:
    stable=(data,y.tobytes())
    metrics=image_metrics(im,y,data);metrics['ms_ssim']=float(calculate_ms_ssim(im,y))
    assert y.size==im.size and data.startswith(b'\xff\xd8' if isinstance(codec,int) else b'SH01')
   if rep and (data,y.tobytes())!=stable:
    raise ValueError(f'Nonrepeatable stream or pixels: {name} repeat {rep+1}')
   if rep==0:
    values=[metrics[t] for t in ['bpp','psnr_db','ms_ssim']]
    assert np.isfinite(values).all() and values[0]>0 and 0<=values[2]<=1.00001
    if not isinstance(codec,int):
     baseline=ref[k+'/'+name]
     cpu=cpu_values.get((k,name),baseline)
     if not gpu: cpu_values[k,name]=values
     ok=check(values,baseline) and check(values,cpu)
     audit.append(dict(codec=k,image=name,device=dev,passed=ok,reference_psnr=baseline[1],delta_bpp=values[0]-cpu[0],delta_psnr=values[1]-cpu[1],delta_ms_ssim=values[2]-cpu[2],**metrics))
     if not ok:print('QUALITY ALERT',audit[-1],flush=True)
   if rep==2 and len(rows)%18==17: print(name,'done',flush=True)
   rows.append(dict(codec=k,device=dev,image=name,repeat=rep+1,encode_ms=(mid-t)*1000,decode_ms=(stop-mid)*1000,**metrics))
 return rows
raw=[];summary=[];cost=[];audit=[];cpu_values={};failed=[]
def save(final=False):
 meta['completed_settings']=len(summary)
 meta['status']='COMPLETE' if final and len(summary)==30 and not meta['errors'] else ('REVIEW' if final else 'PARTIAL')
 for nm,rows in [('measurements',raw),('summary',summary),('complexity',cost),('quality_audit',audit),('excluded',failed)]:
  write(nm+'.csv',rows)
 (f/'environment.json').write_text(json.dumps(meta,indent=2))
 target='LIC_Complexity_results' if final else 'LIC_Complexity_partial'
 tmp=shutil.make_archive(str(out/(target+'_tmp')),'zip',f)
 os.replace(tmp,out/(target+'.zip'))
 print(meta['status'],len(summary),'/30 accepted',flush=True)

def measure(k,dev,codec):
 print('Running',k,dev,flush=True)
 rows=runone(k,dev,codec)
 assert len(rows)==72
 if not isinstance(codec,int):
  checks=[v for v in audit if v['device']==dev and v['codec']==k]
  if len(checks)!=24 or not all(v['passed'] for v in checks):
   failed.extend(rows)
   raise ValueError('See quality_audit.csv for failed images')
 raw.extend(rows)
 s=dict(codec=k,device=dev,backend=('Pillow' if dev=='CPU' else 'TorchVision CUDA') if isinstance(codec,int) else ('CPU' if dev=='CPU' else 'CUDA hybrid'))
 for col in ['bpp','psnr_db','ms_ssim','encode_ms','decode_ms']:
  vals=[q[col] for q in rows];s[col]=st.mean(vals)
  if col.endswith('_ms'):
   s[col+'_median']=st.median(vals);s[col+'_p95']=np.percentile(vals,95)
 s['CPU_decode_750ms']='PASS' if dev=='CPU' and s['decode_ms']<=750 else 'FAIL' if dev=='CPU' else 'N/A'
 print(s);summary.append(s)
 write('measurements.csv',raw);write('summary.csv',summary)
def attempt(k,dev,codec):
 try:measure(k,dev,codec)
 except Exception as exc:
  import traceback
  traceback.print_exc()
  meta['errors'].append(f'{k} {dev}: {exc!r}')
 finally:save()
for k,l in [('A2',.0067),('C1',.0035),('B1',.013),('B2',.025),('C2',.0483)]:
 model,cfg=load_codec(root/k/'epoch_250.pt')
 assert (cfg.num_channels,cfg.latent_channels,cfg.lmbda)==(112,64,l)
 cost.append(profile(model,k))
 attempt(k,'CPU',model)
 model.g_a=Accelerated(model.g_a)
 model.g_s=Accelerated(model.g_s)
 model.eval()
 attempt(k,'CUDA',model)
 del model
for dev in ['CPU','CUDA']:
 for q in [5,10,15,20,25,30,40,50,70,90]:
  attempt('Q'+str(q),dev,q)
  if dev=='CUDA' and not any(s['device']==dev and s['codec']=='Q'+str(q) for s in summary):break
matched=[]
for dev in ['CPU','CUDA']:
 group=[s for s in summary if s['device']==dev]
 jpeg=sorted([s for s in group if s['codec'].startswith('Q')],key=lambda s:s['bpp'])
 rates=[s['bpp'] for s in jpeg]
 if len(rates)<2:continue
 for s in [v for v in group if not v['codec'].startswith('Q')]:
  m=dict(codec=s['codec'],device=dev,bpp=s['bpp'])
  for key in ('psnr_db','ms_ssim','encode_ms','decode_ms'):
   m[key]=s[key];m['JPEG_interp_'+key]=np.interp(s['bpp'],rates,[j[key] for j in jpeg],left=np.nan,right=np.nan)
  matched.append(m)
write('matched.csv',matched)
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
for ax,key in zip(axes.flat,['encode_ms','decode_ms','psnr_db','ms_ssim']):
 for dev,col in [('CPU','#155998'),('CUDA','#00846c')]:
  for jpeg in [False,True]:
   g=[s for s in summary if s['device']==dev and s['codec'].startswith('Q')==jpeg and s['bpp']<.86]
   g.sort(key=lambda v:v['bpp'])
   if g:ax.plot([s['bpp'] for s in g],[s[key] for s in g],'s--' if jpeg else 'o-',color=col,label=dev+(' JPEG' if jpeg else (' hybrid LIC' if dev=='CUDA' else ' LIC')))
 if key.endswith('_ms'):ax.set_yscale('log')
 if key=='decode_ms':ax.axhline(750,color='red',ls=':',label='CPU target')
 ax.set(xlabel='Actual bpp',ylabel=key);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(f/'profile.png',dpi=145)
(f/'method.txt').write_text("""Kodak 24, RGB PIL in and out, batch 1, FP32. Mean and median/p95 across 72 timed calls per setting. Two warm-ups. Synchronized CUDA wall time includes transfers and CPU entropy coding. Excludes loading, file I/O and metrics. Quality measured on first repeat per image, remaining repeats checked for identical bytes and pixels per backend. CUDA LIC is hybrid: g_a and g_s on GPU, hyperprior and entropy on CPU. Quality gates vs archived CPU and available current CPU per image: absolute gaps at most 0.001 bpp, 0.05 dB and 0.001 MS-SSIM. Engineering checks, not statistical bounds. JPEG outputs need not match across implementations. CPU JPEG Pillow 420, CUDA JPEG TorchVision, implementations can differ. Matched JPEG values interpolate means in bpp for context only. CPU target applies to mean. Weights MB counts raw parameters. State size also includes buffers and tables. MAC estimates count dense convolutions, transposed convolutions by input sites, and GDN channel mixing during the actual encode and decode paths. Excludes nonlinearities, entropy coding, borders correction, memory and JPEG. No training.""")
save(True)
print('Results folder',f)

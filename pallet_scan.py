"""Del Monte scanned inspection reader (PDF/JPG/PNG).
Usage: python pallet_scan_fixed.py --input scans --output results
Uses printed grid geometry, not ORB/template homography. Review marked-cell overlays.
"""
import argparse
from pathlib import Path
import cv2
import fitz
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIDES=('Front','Left','Back','Right')
ROWS,COLS=12,15
EXTS={'.pdf','.png','.jpg','.jpeg','.tif','.tiff'}

def pages(path):
    if path.suffix.lower()=='.pdf':
        with fitz.open(path) as doc:
            for i,page in enumerate(doc):
                pix=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
                rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3]
                yield i+1,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    else:
        im=cv2.imread(str(path))
        if im is not None: yield 1,im

def find_grids(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    # Normalize page width so morphology behaves consistently.
    scale=918/w
    im=cv2.resize(gray,(918,round(h*scale)),interpolation=cv2.INTER_AREA)
    mask=cv2.threshold(im,185,255,cv2.THRESH_BINARY_INV)[1]
    vertical=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,24)))
    horizontal=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(24,1)))
    structure=cv2.bitwise_or(vertical,horizontal)
    contours,_=cv2.findContours(structure,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in contours:
        x,y,bw,bh=cv2.boundingRect(c)
        if 220<=bw<=300 and 220<=bh<=310 and .75<bw/bh<1.2:
            boxes.append((x,y,bw,bh))
    if len(boxes)!=4:
        raise ValueError(f'Expected four grid rectangles, found {len(boxes)}; review scan')
    boxes.sort(key=lambda b:b[1]+b[3]/2)
    top=sorted(boxes[:2],key=lambda b:b[0])
    bottom=sorted(boxes[2:],key=lambda b:b[0])
    return dict(zip(SIDES,top+bottom)), im, scale

def analyze(image,threshold):
    boxes,gray,scale=find_grids(image)
    overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    records=[]
    for side,(x,y,w,h) in boxes.items():
        for row in range(ROWS):
            for col in range(COLS):
                # Ignore cell edges to avoid interpreting printed grid lines as damage.
                xa=x+w*col/COLS; xb=x+w*(col+1)/COLS
                ya=y+h*row/ROWS; yb=y+h*(row+1)/ROWS
                mx=(xb-xa)*.23;my=(yb-ya)*.23
                patch=gray[round(ya+my):round(yb-my),round(xa+mx):round(xb-mx)]
                fraction=float(np.mean(patch<115)) if patch.size else 0
                marked=int(fraction>=threshold)
                records.append(dict(side=side,row=row+1,col=col+1,ink_fraction=round(fraction,4),damaged=marked))
                if marked:
                    cv2.rectangle(overlay,(round(xa+2),round(ya+2)),(round(xb-2),round(yb-2)),(0,0,255),2)
        cv2.putText(overlay,side,(x,y-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,100,200),2)
    return records,overlay

def outputs(df,out):
    n=df.source_file.nunique()
    summary=df.groupby(['side','row','col'],as_index=False).agg(damage_count=('damaged','sum'))
    summary['pallets_inspected']=n
    summary['damage_frequency_pct']=(summary.damage_count/n*100).round(2)
    summary.to_csv(out/'damage_summary.csv',index=False)
    for metric,name in [('damage_frequency_pct','damage_heatmaps.png'),('damage_count','damage_heatmaps_counts.png')]:
        fig,axs=plt.subplots(2,2,figsize=(14,10),layout='constrained')
        for ax,side in zip(axs.flat,SIDES):
            a=summary[summary.side==side].pivot(index='row',columns='col',values=metric).to_numpy()
            im=ax.imshow(a,cmap='YlOrRd',vmin=0,vmax=100 if metric=='damage_frequency_pct' else n,aspect='auto')
            ax.set_title(f'{side} — {n} sheet(s)')
            ax.set_xlabel('Column (left to right)');ax.set_ylabel('Row (top to bottom)')
            ax.set_xticks(range(COLS),range(1,COLS+1),fontsize=7)
            ax.set_yticks(range(ROWS),range(1,ROWS+1),fontsize=7)
            ax.set_xticks(np.arange(-.5,COLS,1),minor=True);ax.set_yticks(np.arange(-.5,ROWS,1),minor=True)
            ax.grid(which='minor',color='gray',alpha=.25,linewidth=.4)
        fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.7,label='Percentage of sheets marked' if metric=='damage_frequency_pct' else 'Number of sheets marked')
        fig.savefig(out/name,dpi=170);plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',default='results')
    parser.add_argument('--template',default=None,help='Accepted for compatibility; not used')
    parser.add_argument('--threshold',type=float,default=.16,help='Minimum fraction of dark pixels in cell interior')
    args=parser.parse_args()
    inp=Path(args.input);out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    review_dir=out/'review_overlays';review_dir.mkdir(exist_ok=True)
    records=[];reviews=[]
    for path in sorted(inp.iterdir()):
        if path.suffix.lower() not in EXTS:continue
        try:
            for number,image in pages(path):
                identifier=f'{path.name}#page{number:03d}'
                try:
                    cells,overlay=analyze(image,args.threshold)
                    for c in cells:records.append(dict(source_file=identifier,pallet_id='',date_shift='',lot_code='',**c))
                    cv2.imwrite(str(review_dir/f'{path.stem}_page{number:03d}.png'),overlay)
                    count=sum(c['damaged'] for c in cells)
                    reviews.append(dict(source_file=identifier,alignment_method='grid_geometry',marked_cells=count,needs_review=True,status='processed_review_required'))
                    print(f'{identifier}: {count} marked cells (REVIEW overlay)')
                except Exception as exc:
                    reviews.append(dict(source_file=identifier,alignment_method='failed',marked_cells='',needs_review=True,status=f'ERROR: {exc}'))
                    print(f'WARNING {identifier}: {exc}')
        except Exception as exc:
            reviews.append(dict(source_file=path.name,alignment_method='failed',marked_cells='',needs_review=True,status=f'ERROR: {exc}'))
    pd.DataFrame(reviews).to_csv(out/'scan_review.csv',index=False)
    if not records:raise SystemExit('No successfully processed sheets. Check scan_review.csv')
    df=pd.DataFrame(records);df.to_csv(out/'pallet_cells.csv',index=False)
    outputs(df,out)
    print(f'Processed {df.source_file.nunique()} sheets. Review overlays before relying on data.')

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Rebuild Figure 1 from retained P/E vector panels and verified D/F final values."""
from pathlib import Path
import argparse,csv,hashlib,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib import font_manager
import pymupdf as fitz
ROOT=Path(__file__).resolve().parents[1]
STYLES={
    'vanilla':('Vanilla','#1f77b4','^'),
    'hpinn':('h-PINN','#2ca02c','s'),
    'vanilla_weighted':(r'Vanilla ($\lambda$)','#7f7f7f','o'),
    'multiadam':('MultiAdam','#d62728','D'),
    'bpn':('BPN','#9467bd','h'),
    'varpro':('VarPro-F1','#8c564b','p'),
    'basis_pinn':('Basis-PINN','#008b8b','o'),
    'vp':('VP-PINN (Ours)','#ff7f0e','*'),
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/figure1')
    args=parser.parse_args()
    HERE=OUT=args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    ORIGINAL_FIGURE=ROOT/'paper_results/figures/figure1_original_legacy_source.pdf'
    plotted=[]
    for row in csv.DictReader((ROOT/'paper_results/figure1_points.csv').open()):
        if row['problem'] not in ('darcy','fisher'):continue
        assert row['seed']=='100' and row['n']=='1'
        row['common_validation_loss_unweighted']=float(row['common_validation_loss_unweighted'])
        row['target_relative_l2']=float(row['target_relative_l2'])
        assert row['common_validation_loss_unweighted']>0 and row['target_relative_l2']>0
        plotted.append(row)
    assert {(r['problem'],r['method']) for r in plotted}=={(p,m) for p in ['darcy','fisher'] for m in STYLES}
    legacy={'direct_source_figure': {'sha256': 'd35ae5e2a5cef373eda6ef065b166ff5a9f4bec76734f1c7395baf21ac25c8f1', 'published_page_transform': {'scale': 0.3371899995714585, 'offset_x': 53.999998765399475, 'offset_y': 53.998804976502676}}, 'figure_form_sha256': '417ba31757247029d52ce065e3dc11ef42546bbc4e70a14ac79507ebc09182b5'}
    # Match the typeface, marker palette and published scale of the original 1x4 figure.
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
        'font.size':5.4,'axes.labelsize':5.4,'axes.titlesize':6.74,
        'xtick.labelsize':4.38,'ytick.labelsize':4.38,'legend.fontsize':6.07,
        'axes.linewidth':.27,'pdf.fonttype':42,'ps.fonttype':42})
    width,height=248.4,105.0
    fig=plt.figure(figsize=(width/72,height/72))
    axes=[]
    # Keep the data region vertically aligned with the original P/E PDF axes.
    axis_top=9.844757080078125
    axis_bottom=88.74722290039062
    for i,(problem,title) in enumerate([('darcy',r'Darcy ($\kappa$)'),('fisher',r'Fisher–KPP ($r$)')]):
        left=24.0 if i==0 else 148.0
        aw=97.0
        ax=fig.add_axes([left/width,(height-axis_bottom)/height,aw/width,(axis_bottom-axis_top)/height])
        axes.append(ax)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_title(title,pad=1.8)
        ax.set_axisbelow(True)
        ax.grid(which='major',color='#b0b0b0',linestyle=':',linewidth=.27,alpha=.65)
        ax.grid(which='minor',color='#d4d4d4',linestyle=':',linewidth=.18,alpha=.65)
        ax.xaxis.set_major_locator(LogLocator(base=10,numticks=7))
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
        ax.xaxis.set_minor_locator(LogLocator(base=10,subs=range(2,10),numticks=100))
        ax.yaxis.set_minor_locator(LogLocator(base=10,subs=range(2,10),numticks=100))
        ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='major',length=1.18,width=.27,pad=1.4)
        ax.tick_params(which='minor',length=.674,width=.2,pad=1.4)
        for m,(_,color,marker) in STYLES.items():
            r=next(r for r in plotted if r['problem']==problem and r['method']==m)
            size=47.75 if m=='vp' else 40.0 if m=='basis_pinn' else 22.74
            ax.scatter(r['common_validation_loss_unweighted'],r['target_relative_l2'],
                s=size,marker=marker,facecolor='none' if m=='basis_pinn' else color,
                edgecolor=color if m=='basis_pinn' else 'black',
                linewidth=.75 if m=='basis_pinn' else .30,
                zorder=6 if m=='vp' else 5 if m=='basis_pinn' else 4)
        if problem=='darcy':
            ax.set_xlim(1.8e-5,1.15);ax.set_ylim(3.3e-4,.28)
            ax.set_ylabel(r'relative $L^2$ error  (log)',labelpad=1.2)
        else:
            ax.set_xlim(8e-6,.07);ax.set_ylim(.0038,1.6)
    fig.savefig(HERE/'figure1_darcy_fisher_vector.pdf')
    plt.close(fig)

    # Shared legend: keep all seven original mappings, add a larger hollow teal Basis circle.
    legend_height=17.2
    fig=plt.figure(figsize=(504/72,legend_height/72))
    handles=[]
    for m,(label,color,marker) in STYLES.items():
        handles.append(Line2D([],[],linestyle='none',marker=marker,
            markerfacecolor='none' if m=='basis_pinn' else color,
            markeredgecolor=color if m=='basis_pinn' else 'black',
            markeredgewidth=.6 if m=='basis_pinn' else .28,
            markersize=6.1 if m=='vp' else 5.3 if m=='basis_pinn' else 4.4,
            label=label))
    fig.legend(handles=handles,loc='center',ncol=8,frameon=False,
        handlelength=1.0,handletextpad=.45,columnspacing=1.35,borderaxespad=0)
    fig.savefig(HERE/'figure1_legend_vector.pdf')
    plt.close(fig)

    # Embed PDF vector paths, clipping away only the old x-axis text before relabeling.
    final=fitz.open();page=final.new_page(width=504,height=122.2)
    leftdoc=fitz.open(ORIGINAL_FIGURE)
    assert sha(ORIGINAL_FIGURE)==legacy['direct_source_figure']['sha256']
    # This original Figure PDF content is byte-identical to the published figure form.
    assert hashlib.sha256(leftdoc[0].read_contents()).hexdigest()==legacy['figure_form_sha256']
    # Ticks finish at95.525pt and the old xlabel starts95.927pt in published crop coordinates.
    transform=legacy['direct_source_figure']['published_page_transform']
    scale,offset_x,offset_y=transform['scale'],transform['offset_x'],transform['offset_y']
    left_clip=fitz.Rect((54-offset_x)/scale,(54-offset_y)/scale,
                       (309.6-offset_x)/scale,(149.65-offset_y)/scale)
    page.show_pdf_page(fitz.Rect(0,0,255.6,95.65),leftdoc,0,clip=left_clip)
    rightdoc=fitz.open(HERE/'figure1_darcy_fisher_vector.pdf')
    page.show_pdf_page(fitz.Rect(255.6,0,504,105),rightdoc,0)
    fontfile=font_manager.findfont('DejaVu Sans')
    page.insert_font(fontname='FigureDejaVu',fontfile=fontfile)
    for center,label in [(76.1693267822,'Reported final loss'),(200.0182418823,'Reported final loss'),
                         (255.6+72.5,'Common validation loss'),(255.6+196.5,'Common validation loss')]:
        remainder=page.insert_textbox(fitz.Rect(center-58,95.7,center+58,105),label,
            fontsize=5.4,fontname='FigureDejaVu',align=1,color=(0,0,0))
        assert remainder>=0,(label,remainder)
    legenddoc=fitz.open(HERE/'figure1_legend_vector.pdf')
    page.show_pdf_page(fitz.Rect(0,105,504,122.2),legenddoc,0)
    fp=OUT/'all_benchmarks_1x4.pdf'
    final.save(fp,garbage=4,deflate=True)
    page.get_pixmap(dpi=400).save(OUT/'all_benchmarks_1x4.png')
    # The final figure remains vector-based; previews alone are rasterized.
    assert page.get_images()==[]
    final.close();leftdoc.close();rightdoc.close();legenddoc.close()

    print(OUT/'all_benchmarks_1x4.pdf')


if __name__=='__main__':
    main()

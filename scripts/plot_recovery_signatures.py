"""Plot saved robot-choice outcomes; CPU-only, never run a policy or simulator."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch,Rectangle
    data=json.loads(args.data.read_text(encoding='utf-8'))
    colors={'SUCCESS':'#248c70','WAIT_COMPLETED':'#afb9c5','REJECTED_PRECONDITION':'#e48339'}
    rows=data['cases'];fig,ax=plt.subplots(figsize=(13,4.8),dpi=180)
    fig.patch.set_facecolor('#fbfcfe');ax.set_facecolor('#fbfcfe')
    for y,row in enumerate(rows):
        for index,outcome in enumerate(row['outcomes']):
            if outcome not in colors:raise ValueError('Unreviewed outcome category: '+outcome)
            ax.add_patch(Rectangle((index-.45,y-.29),.9,.58,facecolor=colors[outcome],edgecolor='none'))
        first=row['first_rejection_index']
        if first is not None:ax.scatter([first],[y-.40],marker='v',color='#222e40',s=27,zorder=4)
        if row['task_success']:
            ax.text(len(row['outcomes'])+.25,y,'TASK COMPLETE',va='center',fontsize=8,color='#19765c',weight='bold')
        ax.text(65,y,row['right_label'],va='center',fontsize=9,color='#26334b')
    ax.set_xlim(-1,79);ax.set_ylim(len(rows)-.45,-.9)
    ax.set_yticks(range(len(rows)),[r['label']for r in rows],fontsize=10)
    ax.set_xticks([0,8,16,24,32,40,48,56,63]);ax.set_xlabel('Robot choice index (zero-based)',fontsize=10,labelpad=10)
    ax.tick_params(axis='y',length=0,pad=12);ax.tick_params(axis='x',colors='#65748a')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#e5eaf1',linewidth=.6)
    fig.suptitle('After a rejection: waiting or repeating, without recovery',x=.04,y=.97,ha='left',fontsize=15,weight='bold',color='#192a41')
    fig.text(.04,.89,'Each cell is one recorded robot choice. The triangle marks the first rejection.',fontsize=10,color='#516078')
    legend=[Patch(facecolor=colors[k],label=v)for k,v in[
        ('SUCCESS','Native macro completed'),('WAIT_COMPLETED','WAIT interval elapsed'),('REJECTED_PRECONDITION','Action rejected')]]
    ax.legend(handles=legend,loc='upper left',bbox_to_anchor=(-.005,-.22),ncol=3,frameon=False,fontsize=9)
    fig.text(.04,.025,'Decision count is not elapsed time. WAIT completion is not joint-task completion. Four authored examples; no pooled success-rate claim.',fontsize=8,color='#65748a')
    fig.subplots_adjust(left=.235,right=.97,top=.80,bottom=.28)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for suffix in('.png','.svg'):
        target=args.out.with_suffix(suffix)
        if target.exists():raise FileExistsError('Preserve previous figure: '+str(target))
        fig.savefig(target,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':main()

"""Make the two charts and the customer table for the report."""
import matplotlib
# Save the charts as files without opening a window for each one.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, TEAL, BLUE, GOLD, MID = "#122E3D", "#006C65", "#466584", "#F3B551", "#47606D"
LIGHT, RULE = "#EDF5F4", "#D4E0E2"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def title(fig, line1, line2):
    fig.text(.035, .94, line1, va="top", fontsize=21, weight="bold")
    fig.text(.035, .94 - .42/fig.get_figheight(), line2, va="top", color=MID, fontsize=14)


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", metadata={"Software": "INST414"})
    plt.close(fig)


def pair(out, rows):
    # These two customers spent almost the same total on different mixes of products.
    fig = plt.figure(figsize=(10, 3.95))
    title(fig, "Two accounts, just 21 units apart",
          "Annual spending across the three proposed categories, in monetary units")
    ax = fig.add_axes([.036, .06, .93, .61])
    ax.set_xlim(-4200, 29300)
    ax.set_ylim(-.7, 2.05)
    ax.axis("off")
    # Use the same order and colors for the legend and both bars.
    keys = ["Grocery", "Milk", "Detergents_Paper"]
    for x, name, col in zip([0, 8000, 13200], ["Groceries", "Milk", "Detergents and paper"],
                             [TEAL, BLUE, GOLD]):
        ax.scatter(x, 1.76, c=col, marker="s", s=135)
        ax.text(x+600, 1.76, name, va="center", fontsize=14)
    ax.text(29200, 1.76, "Total", ha="right", va="center", fontsize=14, weight="bold")
    for y, idx in [(1, 421), (0, 254)]:
        ax.text(-4200, y, f"Row {idx}", fontsize=15, va="center", weight="bold")
        # Start each section of the bar where the previous category ended.
        left = 0
        for key, col in zip(keys, [TEAL, BLUE, GOLD]):
            amount = int(rows.loc[idx, key])
            ax.barh(y, amount, left=left, height=.65, color=col)
            # Move the label below the bar if the section is too narrow.
            if amount > 2000:
                ax.text(left+amount/2, y, f"{amount:,}", ha="center", va="center",
                        color=INK if col == GOLD else "white", fontsize=15, weight="bold")
            else:
                ax.annotate(f"{amount:,}", (left+amount/2, y-.31), (left-1600, y-.62),
                            ha="right", va="center", fontsize=14, weight="bold",
                            arrowprops={"arrowstyle":"-", "color":INK, "lw":1.25})
            left += amount
        ax.text(29200, y, f"{left:,}", ha="right", va="center", fontsize=15, weight="bold")
    save(fig, out / "01_pair.png")


def profiles(out, med):
    # Compare the 18 shortlisted accounts with the other 36 in the same group.
    fig = plt.figure(figsize=(10, 5.7))
    title(fig, "The biggest gaps are in groceries and supplies",
          "Median annual spending per account, in monetary units")
    ax = fig.add_axes([.035,.065,.93,.72])
    ax.set_xlim(-5500, 20500)
    ax.set_ylim(-.85, 6.4)
    ax.axis("off")
    # Add guide lines so readers can estimate amounts from the dots.
    for x in [0, 5000, 10000]:
        ax.plot([x,x], [-.42,5.4], color=RULE, zorder=0)
        ax.text(x,-.76, f"{x:,}", ha="center", fontsize=12, color=MID)
    for x, label, color, marker in [(16000,"Flagged (18)",TEAL,"o"),(20450,"Others (36)",BLUE,"D")]:
        ax.text(x, 6.1, label, ha="right", va="center", fontsize=13, weight="bold", color=color)
        ax.scatter(x-(4250 if marker == "o" else 3600),6.1, s=86, marker=marker, color=color)
    ax.text(-5500,6.1,"Category", va="center", fontsize=13, weight="bold", color=MID)
    for i,(key,name) in enumerate([("Grocery","Groceries"),("Detergents_Paper","Detergents\nand paper"),
                ("Milk","Milk"),("Fresh","Fresh"),("Frozen","Frozen"),("Delicassen","Deli")]):
        y = 5-i
        # Each row shows the two groups' median spending on one category.
        a,b = med.loc[key, ["shortlist","other"]]
        ax.text(-5500,y,name,va="center", fontsize=14, weight="bold" if i < 2 else "normal")
        # A longer line means a bigger gap between the two medians.
        ax.plot([a,b],[y,y],color="#A8B9BE",lw=3,zorder=1)
        for v,x,col,m in [(a,16000,TEAL,"o"),(b,20450,BLUE,"D")]:
            ax.scatter(v,y,color=col,marker=m,s=135,edgecolor="white",zorder=2)
            ax.text(x,y,f"{v:,.1f}".removesuffix(".0"),ha="right",va="center",
                    fontsize=15,color=col,weight="bold" if i<2 else "normal")
    save(fig, out / "02_medians.png")


def table(out, short):
    # The accounts that made the list most often are already sorted to the top.
    fig = plt.figure(figsize=(10, 10.4))
    title(fig, "14 of the 18 accounts made the list every time",
          "All 18 are recorded as Horeca. The original model predicted retail for each.")
    ax = fig.add_axes([.035, .062, .93, .797])
    ax.set_xlim(0,100)
    ax.set_ylim(-.5,18.8)
    ax.axis("off")
    # Use the same five column positions for the headings and the numbers.
    xx = [2,31,49,76,98]
    ax.axhspan(17.5,18.8,color=INK)
    for i,s in enumerate(["Row","Groceries","Milk","Detergents\nand paper","Times listed\nout of 100"]):
        ax.text(xx[i],18.15,s,ha="right" if i else "left",va="center",
                color="white",weight="bold",fontsize=14)
    for j,(idx,r) in enumerate(short.iterrows()):
        y = 17-j
        # Shade every other row so it's easier to read across the table.
        if j%2==0:
            ax.axhspan(y-.5,y+.5,color=LIGHT)
        # Draw a line below the 14 accounts that made the list in all 100 runs.
        if j==14:
            ax.axhline(y+.5, color=TEAL,lw=1.5)
        values = [idx,r.Grocery,r.Milk,r.Detergents_Paper,r.retail_calls_of_100]
        for i,v in enumerate(values):
            ax.text(xx[i], y, f"{v:,}", ha="right" if i else "left", va="center", fontsize=15,
                    weight="bold" if i in (0,4) else "normal",
                    color=TEAL if i==4 and j<14 else INK)
    fig.text(.035,.023,"Spending is annual, in monetary units. Row numbers start at 1 after the CSV header.",
             fontsize=13,color=MID)
    save(fig, out / "03_shortlist.png")


def make_figures(out, medians, short, candidates):
    pair(out, candidates)
    profiles(out, medians)
    table(out, short)

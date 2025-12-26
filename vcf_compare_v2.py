import os
import glob
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from upsetplot import from_memberships, plot
from jinja2 import Template
import base64
from io import BytesIO
import gzip
import concurrent.futures
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

def parse_info(info_str):
    """
    Parses the VCF INFO string into a dictionary.
    """
    info_dict = {}
    for item in info_str.split(';'):
        if '=' in item:
            key, val = item.split('=', 1)
            info_dict[key] = val
        else:
            info_dict[item] = True
    return info_dict

def apply_htslib_filter(chrom, pos, ref, alt, qual, info_dict, format_str, sample_str):
    """
    Applies HTSlib filtering rules for SNPs and Indels.
    Returns True if the variant should be FILTERED OUT (failed), False if it passes.
    """
    try:
        qual_val = float(qual) if qual != '.' else 255 # Assume high quality if missing/dot for now, or 0? HTSlib says QUAL is not great for indels.
    except ValueError:
        qual_val = 0

    # Extract common INFO fields with defaults
    dp = float(info_dict.get('DP', 0))
    mqbz = float(info_dict.get('MQBZ', 0))
    rpbz = float(info_dict.get('RPBZ', 0))
    scbz = float(info_dict.get('SCBZ', 0))
    
    # Determine type
    is_indel = len(ref) != len(alt)
    
    if not is_indel:
        # SNP Rules
        # QUAL <= 10 || DP > 35 || MQBZ < -3 || RPBZ < -3 || RPBZ > 3 || SCBZ > 3
        if qual_val <= 10: return True
        if dp > 35: return True # Note: This is for shallow data. Deep data is > 250. Keeping 35 as per plan/shallow default.
        if mqbz < -3: return True
        if rpbz < -3 or rpbz > 3: return True
        if scbz > 3: return True
        
        # FORMAT/SP > 32 (Shallow)
        # Need to parse FORMAT and SAMPLE
        if 'SP' in format_str:
            fmt_parts = format_str.split(':')
            smp_parts = sample_str.split(':')
            try:
                sp_idx = fmt_parts.index('SP')
                sp_val = float(smp_parts[sp_idx])
                if sp_val > 32: return True
            except (ValueError, IndexError):
                pass

    else:
        # Indel Rules
        # IDV < 2 || IMF < 0.1 || RPBZ + SCBZ > 9 || MQBZ < -3
        idv = float(info_dict.get('IDV', 0))
        imf = float(info_dict.get('IMF', 0))
        
        if idv < 2: return True
        if imf < 0.1: return True
        if (rpbz + scbz) > 9: return True
        if mqbz < -3: return True
        
    return False

def parse_vcf(args_tuple):
    """
    Parses a VCF file and returns a DataFrame of variants and statistics.
    Focuses on CHROM, POS, REF, ALT, FILTER, GT.
    Handles both .vcf and .vcf.gz files.
    
    args_tuple: (file_path, apply_filters)
    """
    file_path, apply_filters = args_tuple
    
    variants = []
    # Remove extensions to get sample name
    sample_name = os.path.basename(file_path).replace('.vcf', '').replace('.gz', '')
    
    if file_path.endswith('.gz'):
        open_func = gzip.open
        mode = 'rt'
    else:
        open_func = open
        mode = 'r'
    
    # Stats counters
    total_vars = 0
    pass_vars = 0
    filtered_vars = 0 # New counter for HTSlib filters
    snvs = 0
    indels = 0
    transitions = 0
    transversions = 0
    het = 0
    hom = 0
    
    ts_pairs = {('A', 'G'), ('G', 'A'), ('C', 'T'), ('T', 'C')}
    
    with open_func(file_path, mode) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 5:
                continue
                
            chrom = parts[0]
            pos = parts[1]
            ref = parts[3]
            alt = parts[4]
            qual = parts[5]
            filter_status = parts[6] if len(parts) > 6 else '.'
            info_str = parts[7] if len(parts) > 7 else '.'
            format_str = parts[8] if len(parts) > 8 else ''
            sample_str = parts[9] if len(parts) > 9 else ''
            
            # Apply HTSlib filters if requested
            if apply_filters:
                info_dict = parse_info(info_str)
                if apply_htslib_filter(chrom, pos, ref, alt, qual, info_dict, format_str, sample_str):
                    filtered_vars += 1
                    continue # Skip this variant
            
            # Create a unique identifier for the variant
            variant_id = f"{chrom}:{pos}:{ref}:{alt}"
            variants.append(variant_id)
            
            total_vars += 1
            
            # PASS count
            if filter_status == 'PASS':
                pass_vars += 1
                
            # SNV/Indel/TsTv
            if len(ref) == 1 and len(alt) == 1:
                snvs += 1
                if (ref, alt) in ts_pairs:
                    transitions += 1
                else:
                    transversions += 1
            else:
                indels += 1
                
            # Het/Hom (assuming GT is the first field in sample column, index 9)
            if len(parts) > 9:
                gt_index = format_str.split(':').index('GT') if 'GT' in format_str.split(':') else 0
                gt = sample_str.split(':')[gt_index]
                
                if '/' in gt:
                    alleles = gt.split('/')
                elif '|' in gt:
                    alleles = gt.split('|')
                else:
                    alleles = []
                    
                if len(alleles) == 2:
                    if alleles[0] != alleles[1]:
                        het += 1
                    elif alleles[0] == alleles[1] and alleles[0] != '.':
                        hom += 1

    tstv = 0.0 if transversions == 0 else transitions / transversions
    het_hom = 0.0 if hom == 0 else het / hom
    pass_pct = 0.0 if total_vars == 0 else (pass_vars / total_vars) * 100
    
    stats = {
        'Total Variants': total_vars,
        'PASS Count': pass_vars,
        'PASS %': pass_pct,
        'SNVs': snvs,
        'Indels': indels,
        'Ts/Tv Ratio': tstv,
        'Het/Hom Ratio': het_hom,
        'HTSlib Filtered': filtered_vars
    }
            
    return sample_name, set(variants), stats

def calculate_similarity(df):
    """
    Calculates Jaccard similarity between all pairs of samples.
    """
    samples = df.columns
    n_samples = len(samples)
    similarity_matrix = pd.DataFrame(index=samples, columns=samples, dtype=float)
    
    for i in range(n_samples):
        for j in range(n_samples):
            name1 = samples[i]
            name2 = samples[j]
            
            # Intersection: variants present in both
            intersection = df[(df[name1]) & (df[name2])].shape[0]
            # Union: variants present in either
            union = df[(df[name1]) | (df[name2])].shape[0]
            
            if union == 0:
                jaccard = 0.0
            else:
                jaccard = intersection / union
                
            similarity_matrix.loc[name1, name2] = jaccard
            
    return similarity_matrix

def plot_upset(df, min_subset_size=0, max_subset_rank=None):
    """
    Generates an UpSet plot and returns it as a base64 string.
    """
    # Create a copy to avoid modifying original
    df_upset = df.copy()
    samples = list(df.columns)
    # Convert booleans to index
    df_upset = df_upset.set_index(samples)
    
    # Calculate figure size based on number of subsets if max_subset_rank is large
    # Default figsize is (10, 6)
    figsize = (10, 6)
    if max_subset_rank and max_subset_rank > 20:
        figsize = (12, 8)
    
    plt.figure(figsize=figsize)
    
    # plot returns a dictionary of axes
    # We use min_subset_size and max_subset_rank (if provided) to filter
    upset = plot(df_upset, 
                 orientation='horizontal', 
                 show_counts=True,
                 min_subset_size=min_subset_size,
                 max_subset_rank=max_subset_rank)
    
    # Rotate counts to avoid clutter and add spacing
    # The counts are text objects on the 'intersections' axis
    ax = upset['intersections']
    ylim = ax.get_ylim()
    y_range = ylim[1] - ylim[0]
    offset = y_range * 0.02 # Add 2% padding
    
    for text in ax.texts:
        text.set_rotation(90)
        text.set_va('bottom')
        x, y = text.get_position()
        text.set_position((x, y + offset))
    
    # Save to buffer
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close('all')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def plot_heatmap(similarity_df):
    """
    Generates a heatmap of the similarity matrix.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(similarity_df, annot=True, cmap='coolwarm', vmin=0, vmax=1)
    plt.title('Jaccard Similarity Index')
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close('all')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def plot_dendrogram(similarity_df):
    """
    Generates a phylogenetic tree (dendrogram) based on Jaccard distance.
    """
    # Convert similarity to distance (1 - similarity)
    distance_matrix = 1 - similarity_df
    
    # Ensure symmetric and zero diagonal (though 1-Jaccard should be)
    # Linkage expects a condensed distance matrix or a collection of observation vectors
    # We use squareform to convert to condensed distance matrix
    condensed_dist = squareform(distance_matrix, checks=False)
    
    # Hierarchical clustering
    Z = linkage(condensed_dist, method='average')
    
    plt.figure(figsize=(10, 6))
    dendrogram(Z, labels=similarity_df.columns, leaf_rotation=90)
    plt.title('Sample Clustering (Dendrogram)')
    plt.ylabel('Distance (1 - Jaccard Index)')
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close('all')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def generate_html_report(output_file, stats_table, similarity_matrix, upset_plot, heatmap_plot, dendrogram_plot):
    """
    Generates the HTML report.
    """
    template_str = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>VCF Comparison Report v2</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            h1, h2 { color: #333; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
            .plot-container { margin-bottom: 40px; text-align: center; }
            img { max-width: 100%; height: auto; border: 1px solid #ddd; padding: 10px; }
        </style>
    </head>
    <body>
        <h1>VCF Comparison Report v2</h1>
        
        <h2>Summary Statistics</h2>
        <div>
            {{ stats_table }}
        </div>
        
        <h2>Variant Intersection (UpSet Plot)</h2>
        <div class="plot-container">
            <img src="data:image/png;base64,{{ upset_plot }}" alt="UpSet Plot">
        </div>
        
        <h2>Similarity Matrix (Jaccard Index)</h2>
        <div class="plot-container">
            <img src="data:image/png;base64,{{ heatmap_plot }}" alt="Similarity Heatmap">
            <div>
                {{ similarity_table }}
            </div>
        </div>
        
        <h2>Phylogenetic Tree (Dendrogram)</h2>
        <div class="plot-container">
            <img src="data:image/png;base64,{{ dendrogram_plot }}" alt="Dendrogram">
        </div>
        
    </body>
    </html>
    """
    
    template = Template(template_str)
    html_content = template.render(
        stats_table=stats_table.to_html(classes='table'),
        similarity_table=similarity_matrix.to_html(classes='table'),
        upset_plot=upset_plot,
        heatmap_plot=heatmap_plot,
        dendrogram_plot=dendrogram_plot
    )
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    print(f"Report generated: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Compare VCF files and generate HTML report (v2 with HTSlib filtering).")
    parser.add_argument('vcf_files', nargs='*', help='List of VCF files to compare. If empty, scans current directory.')
    parser.add_argument('--output-dir', default='.', help='Directory to save the report')
    parser.add_argument('--output-prefix', default='vcf_comparison_report_v2', help='Prefix for the output report filename')
    parser.add_argument('--min-intersection', type=int, default=0, help='Minimum intersection size to plot')
    parser.add_argument('--top-intersections', type=int, default=40, help='Max number of intersections to plot')
    parser.add_argument('--threads', type=int, default=None, help='Number of threads for parallel processing (default: CPU count)')
    parser.add_argument('--apply-filters', action='store_true', help='Apply HTSlib filtering rules (QUAL, DP, MQBZ, etc.)')
    args = parser.parse_args()

    # 1. Identify VCF files
    vcf_files = args.vcf_files
    if not vcf_files:
        print("No files provided, scanning current directory...")
        vcf_files = glob.glob("*.vcf") + glob.glob("*.vcf.gz")
        if not vcf_files:
            print("No VCF files found in current directory.")
            return
    
    # 2. Prepare Output Path
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    output_file = os.path.join(args.output_dir, f"{args.output_prefix}.html")

    # 3. Parse VCFs
    print(f"Parsing {len(vcf_files)} VCF files with {args.threads if args.threads else 'auto'} threads...")
    if args.apply_filters:
        print("  Applying HTSlib filtering rules.")
        
    sample_variants = {}
    all_variants = set()
    stats_data = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.threads) as executor:
        # Pass tuple of (file, apply_filters)
        future_to_file = {executor.submit(parse_vcf, (f, args.apply_filters)): f for f in vcf_files}
        for future in concurrent.futures.as_completed(future_to_file):
            vcf_file = future_to_file[future]
            try:
                name, variants, stats = future.result()
                sample_variants[name] = variants
                # Store stats for later use
                stats['Sample'] = name
                stats_data.append(stats)
                
                all_variants.update(variants)
                print(f"  Loaded {name}: {len(variants)} variants")
            except Exception as e:
                print(f"  Error loading {vcf_file}: {e}")

    if not sample_variants:
        print("No valid VCF data loaded.")
        return

    # 4. Create Presence/Absence Matrix
    print("Creating variant matrix...")
    matrix_data = []
    sorted_all_variants = sorted(list(all_variants))
    
    for var in sorted_all_variants:
        row = {'variant': var}
        for name, variants in sample_variants.items():
            row[name] = var in variants
        matrix_data.append(row)
        
    df = pd.DataFrame(matrix_data)
    df.set_index('variant', inplace=True)
    
    # 5. Calculate Statistics
    print("Calculating statistics...")
    # Stats are already calculated during parsing
    stats_df = pd.DataFrame(stats_data)
    # Reorder columns
    cols = ['Sample', 'Total Variants', 'PASS Count', 'PASS %', 'SNVs', 'Indels', 'Ts/Tv Ratio', 'Het/Hom Ratio', 'HTSlib Filtered']
    stats_df = stats_df[cols]
    
    # Format floats
    stats_df['PASS %'] = stats_df['PASS %'].map('{:.2f}%'.format)
    stats_df['Ts/Tv Ratio'] = stats_df['Ts/Tv Ratio'].map('{:.2f}'.format)
    stats_df['Het/Hom Ratio'] = stats_df['Het/Hom Ratio'].map('{:.2f}'.format)
    
    # 6. Calculate Similarity
    print("Calculating similarity...")
    similarity_matrix = calculate_similarity(df)
    
    # 7. Generate Plots
    print("Generating plots...")
    upset_b64 = plot_upset(df, min_subset_size=args.min_intersection, max_subset_rank=args.top_intersections)
    heatmap_b64 = plot_heatmap(similarity_matrix)
    dendrogram_b64 = plot_dendrogram(similarity_matrix)
    
    # 8. Generate Report
    print("Generating HTML report...")
    generate_html_report(output_file, stats_df, similarity_matrix, upset_b64, heatmap_b64, dendrogram_b64)

if __name__ == "__main__":
    main()

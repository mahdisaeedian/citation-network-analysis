import os
import re
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import seaborn as sns


class ScientometricsAnalyzer:
    def __init__(self, file_pattern="download {}-{}.txt"):
        """
        Initialize the scientometrics analyzer

        Args:
            file_pattern: Pattern for file names (e.g., "download {}-{}.txt")
        """
        self.file_pattern = file_pattern
        self.references = []
        self.keywords = []
        self.abstracts = []
        self.titles = []
        self.authors = []
        self.years = []
        self.citations = []

    def read_files(self, start=1, end=500, step=499, directory="."):
        """
        Read reference files in the specified format

        Args:
            start: Starting number
            end: Ending number
            step: Step size (default 499 for a-a+499 format)
            directory: Directory containing the files
        """
        current = start
        files_read = 0

        while current <= end:
            file_end = min(current + step, end)
            filename = self.file_pattern.format(current, file_end)
            filepath = os.path.join(directory, filename)

            if os.path.exists(filepath):
                print(f"Reading {filename}...")
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    self._parse_references(content)
                files_read += 1
            else:
                print(f"File not found: {filename}")

            current = file_end + 1

        print(f"\nTotal files read: {files_read}")
        print(f"Total references parsed: {len(self.references)}")
        return files_read

    def _parse_references(self, content):
        """Parse references from file content"""
        # Split by common reference delimiters
        entries = re.split(r'\n\n+|\nPT |PT ', content)

        for entry in entries:
            if len(entry.strip()) < 50:
                continue

            ref = {
                'title': self._extract_field(entry, ['TI', 'Title']),
                'authors': self._extract_field(entry, ['AU', 'Authors', 'AF']),
                'year': self._extract_year(entry),
                'abstract': self._extract_field(entry, ['AB', 'Abstract']),
                'keywords': self._extract_keywords(entry),
                'journal': self._extract_field(entry, ['SO', 'Journal', 'JI']),
                'doi': self._extract_field(entry, ['DI', 'DOI']),
                'citations': self._extract_citations(entry),
                'raw': entry
            }

            if ref['title'] or ref['abstract']:
                self.references.append(ref)
                if ref['title']:
                    self.titles.append(ref['title'])
                if ref['abstract']:
                    self.abstracts.append(ref['abstract'])
                if ref['keywords']:
                    self.keywords.extend(ref['keywords'])
                if ref['authors']:
                    self.authors.append(ref['authors'])
                if ref['year']:
                    self.years.append(ref['year'])
                if ref['citations']:
                    self.citations.append(ref['citations'])

    def _extract_field(self, text, field_tags):
        """Extract field from reference text"""
        for tag in field_tags:
            pattern = rf'{tag}\s+(.*?)(?:\n[A-Z]{{2}}\s|\n\n|\Z)'
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return ""

    def _extract_year(self, text):
        """Extract publication year"""
        patterns = [
            r'PY\s+(\d{4})',
            r'Year[:\s]+(\d{4})',
            r'\b(19\d{2}|20\d{2})\b'
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                year = int(match.group(1))
                if 1900 <= year <= 2025:
                    return year
        return None

    def _extract_keywords(self, text):
        """Extract keywords from reference"""
        patterns = [
            r'DE\s+(.*?)(?:\n[A-Z]{2}\s|\n\n|\Z)',
            r'ID\s+(.*?)(?:\n[A-Z]{2}\s|\n\n|\Z)',
            r'Keywords[:\s]+(.*?)(?:\n[A-Z]|\n\n|\Z)'
        ]

        # List of terms to exclude (non-keywords)
        exclude_terms = {
            # Years
            *[str(year) for year in range(1900, 2030)],
            # Common numbers
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            # Single letters
            *'abcdefghijklmnopqrstuvwxyz',
            # Common non-keywords
            'et al', 'pp', 'vol', 'no', 'ed', 'eds', 'inc', 'ltd',
            'www', 'http', 'https', 'doi', 'isbn', 'issn'
        }

        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                kw_text = match.group(1)
                keywords = re.split(r'[;,]\s*|\n', kw_text)
                # Filter out invalid keywords
                valid_keywords = []
                for k in keywords:
                    k_clean = k.strip().lower()
                    # Must be at least 3 chars, not all digits, not in exclude list
                    if (len(k_clean) >= 3 and
                            not k_clean.isdigit() and
                            k_clean not in exclude_terms and
                            # FIXED LINE: Added '$' and closing quote/parenthesis
                            not re.match(r'^\d{4}$', k_clean)):  # Not a year
                        valid_keywords.append(k.strip())
                return valid_keywords
        return []

    def _extract_citations(self, text):
        """Extract citation count"""
        pattern = r'TC\s+(\d+)|Citations[:\s]+(\d+)'
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1) or match.group(2))
        return 0

    def analyze_keywords(self, top_n=30):
        """Analyze keyword frequency"""
        if not self.keywords:
            print("No keywords found in the dataset")
            return Counter()

        # Clean and normalize keywords
        cleaned_kw = [kw.lower().strip() for kw in self.keywords if len(kw) > 2]
        kw_counter = Counter(cleaned_kw)

        print(f"\nTop {top_n} Keywords:")
        for kw, count in kw_counter.most_common(top_n):
            print(f"  {kw}: {count}")

        return kw_counter

    def topic_modeling(self, n_topics=5, n_words=10):
        """Perform topic modeling using LDA"""
        if not self.abstracts and not self.titles:
            print("No text content available for topic modeling")
            return None, None, None

        # Combine titles and abstracts
        documents = []
        for i, ref in enumerate(self.references):
            text = f"{ref['title']} {ref['abstract']}"
            if text.strip():
                documents.append(text)

        if len(documents) < 2:
            print("Insufficient documents for topic modeling")
            return None, None, None

        print(f"\nPerforming topic modeling on {len(documents)} documents...")

        # Vectorize
        vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.8,
            stop_words='english',
            ngram_range=(1, 2)
        )

        doc_term_matrix = vectorizer.fit_transform(documents)

        # LDA
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20
        )
        lda.fit(doc_term_matrix)

        # Get feature names
        feature_names = vectorizer.get_feature_names_out()

        # Display topics
        print(f"\nTop {n_words} words per topic:")
        topics = []
        for idx, topic in enumerate(lda.components_):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics.append(top_words)
            print(f"\nTopic {idx + 1}:")
            print(f"  {', '.join(top_words)}")

        return lda, vectorizer, topics

    def create_keyword_network(self, min_cooccurrence=2, top_n=50):
        """Create keyword co-occurrence network"""
        if not self.references:
            print("No references available for network analysis")
            return None

        # Build co-occurrence matrix
        cooccurrence = defaultdict(lambda: defaultdict(int))

        for ref in self.references:
            kws = [k.lower().strip() for k in ref['keywords'] if len(k) > 2]
            # Remove duplicates within same paper
            kws = list(set(kws))
            for i, kw1 in enumerate(kws):
                for kw2 in kws[i + 1:]:
                    cooccurrence[kw1][kw2] += 1
                    cooccurrence[kw2][kw1] += 1

        # Build graph
        G = nx.Graph()

        # Get top keywords by frequency
        kw_freq = Counter([k.lower() for k in self.keywords if len(k) > 2])
        top_keywords = set([kw for kw, _ in kw_freq.most_common(top_n)])

        # Add edges with weight filter
        edge_count = 0
        for kw1 in top_keywords:
            for kw2, count in cooccurrence[kw1].items():
                if kw2 in top_keywords and count >= min_cooccurrence and kw1 < kw2:  # Avoid duplicates
                    G.add_edge(kw1, kw2, weight=count)
                    edge_count += 1

        # Add node attributes
        for node in G.nodes():
            G.nodes[node]['frequency'] = kw_freq[node]

        print(f"\nKeyword network created:")
        print(f"  Nodes: {G.number_of_nodes()}")
        print(f"  Edges: {G.number_of_edges()}")
        print(f"  Isolated nodes: {len(list(nx.isolates(G)))}")

        return G

    def visualize_keyword_network(self, G, figsize=(20, 16), output_file='keyword_network.png',
                                  layout='force', show_edge_labels=True):
        """Visualize keyword co-occurrence network with better readability"""
        if G is None or G.number_of_nodes() == 0:
            print("No network to visualize")
            return

        # Remove isolated nodes for cleaner visualization
        G_clean = G.copy()
        G_clean.remove_nodes_from(list(nx.isolates(G_clean)))

        if G_clean.number_of_nodes() == 0:
            print("No connected nodes to visualize")
            return

        print(f"Visualizing network with {G_clean.number_of_nodes()} nodes and {G_clean.number_of_edges()} edges")

        fig = plt.figure(figsize=figsize)
        ax = plt.gca()

        # Choose layout algorithm for better spacing
        if layout == 'force':
            # Spring layout with better spacing
            pos = nx.spring_layout(G_clean, k=3.5, iterations=100, seed=42, scale=2)
        elif layout == 'kamada':
            # Kamada-Kawai layout for better aesthetic
            pos = nx.kamada_kawai_layout(G_clean, scale=2)
        else:
            # Circular layout for very dense networks
            pos = nx.circular_layout(G_clean, scale=2)

        # Calculate node metrics for sizing and coloring
        node_frequencies = [G_clean.nodes[node]['frequency'] for node in G_clean.nodes()]
        degree_centrality = nx.degree_centrality(G_clean)
        betweenness = nx.betweenness_centrality(G_clean, weight='weight')

        # Node sizes based on frequency (scaled better)
        max_freq = max(node_frequencies)
        min_size, max_size = 800, 4000
        node_sizes = [min_size + (G_clean.nodes[node]['frequency'] / max_freq) * (max_size - min_size)
                      for node in G_clean.nodes()]

        # Node colors based on betweenness centrality (importance in network)
        node_colors = [betweenness[node] for node in G_clean.nodes()]

        # Edge widths based on co-occurrence weight
        edge_weights = [G_clean[u][v]['weight'] for u, v in G_clean.edges()]
        max_weight = max(edge_weights) if edge_weights else 1
        edge_widths = [1 + (G_clean[u][v]['weight'] / max_weight) * 5 for u, v in G_clean.edges()]

        # Draw edges first (below nodes)
        edges = nx.draw_networkx_edges(
            G_clean, pos,
            width=edge_widths,
            alpha=0.4,
            edge_color='gray',
            connectionstyle='arc3,rad=0.1'
        )

        # Draw nodes with colormap
        nodes = nx.draw_networkx_nodes(
            G_clean, pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.plasma,
            alpha=0.85,
            edgecolors='white',
            linewidths=2.5,
            vmin=0,
            vmax=max(node_colors) if node_colors else 1
        )

        # Draw labels with better positioning and background
        labels = {}
        for node in G_clean.nodes():
            # Truncate long keywords
            label = node if len(node) <= 25 else node[:22] + '...'
            labels[node] = label

        # Draw labels with white background for readability
        for node, (x, y) in pos.items():
            label = labels[node]
            # Add white background box
            ax.text(x, y, label,
                    fontsize=8,
                    fontweight='bold',
                    ha='center',
                    va='center',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='white',
                              edgecolor='gray',
                              alpha=0.9,
                              linewidth=1),
                    zorder=1000)

        # Add edge labels for strong connections
        if show_edge_labels:
            strong_edges = [(u, v) for u, v in G_clean.edges()
                            if G_clean[u][v]['weight'] >= max_weight * 0.6]
            edge_labels = {(u, v): str(G_clean[u][v]['weight'])
                           for u, v in strong_edges}
            if edge_labels:
                nx.draw_networkx_edge_labels(
                    G_clean, pos,
                    edge_labels=edge_labels,
                    font_size=7,
                    font_color='red',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7)
                )

        # Add colorbar for node importance
        sm = plt.cm.ScalarMappable(
            cmap=plt.cm.plasma,
            norm=plt.Normalize(vmin=0, vmax=max(node_colors) if node_colors else 1)
        )
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Network Centrality (Importance)', rotation=270, labelpad=20, fontsize=11)

        plt.title(
            'Keyword Co-occurrence Network\n(Node size = frequency, Color = centrality, Edge width = co-occurrence strength)',
            fontsize=16, fontweight='bold', pad=20)
        plt.axis('off')
        plt.tight_layout()

        # Save with high DPI for clarity
        plt.savefig(output_file, dpi=400, bbox_inches='tight', facecolor='white')
        print(f"Network visualization saved to {output_file}")
        plt.show()

        # Print network statistics
        print(f"\nNetwork Statistics:")
        print(f"  Nodes: {G_clean.number_of_nodes()}")
        print(f"  Edges: {G_clean.number_of_edges()}")
        print(f"  Density: {nx.density(G_clean):.4f}")
        print(f"  Average degree: {sum(dict(G_clean.degree()).values()) / G_clean.number_of_nodes():.2f}")

        # Find and print most central keywords
        top_central = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\nTop 10 Most Central Keywords (bridges between topics):")
        for kw, centrality in top_central:
            print(f"  {kw}: {centrality:.4f}")

    def create_interactive_network(self, G, output_file='keyword_network_interactive.html'):
        """Create an interactive HTML network visualization for better exploration"""
        if G is None or G.number_of_nodes() == 0:
            print("No network to create interactive visualization")
            return

        # Remove isolated nodes
        G_clean = G.copy()
        G_clean.remove_nodes_from(list(nx.isolates(G_clean)))

        if G_clean.number_of_nodes() == 0:
            print("No connected nodes for interactive visualization")
            return

        print(f"Creating interactive HTML network...")

        # Calculate node metrics
        betweenness = nx.betweenness_centrality(G_clean, weight='weight')
        degree_centrality = nx.degree_centrality(G_clean)

        # Get layout positions
        pos = nx.kamada_kawai_layout(G_clean, scale=1000)

        # Build HTML with D3.js visualization
        nodes_data = []
        for node in G_clean.nodes():
            nodes_data.append({
                'id': node,
                'label': node,
                'frequency': G_clean.nodes[node]['frequency'],
                'centrality': betweenness[node],
                'degree': degree_centrality[node],
                'x': pos[node][0],
                'y': pos[node][1]
            })

        edges_data = []
        for u, v in G_clean.edges():
            edges_data.append({
                'source': u,
                'target': v,
                'weight': G_clean[u][v]['weight']
            })

        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Interactive Keyword Network</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
    <style>
        body {{
            margin: 0;
            padding: 20px;
            font-family: Arial, sans-serif;
            background: #f5f5f5;
        }}
        #container {{
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            padding: 20px;
        }}
        #network {{
            border: 1px solid #ddd;
            background: white;
        }}
        .node {{
            cursor: pointer;
            stroke: #fff;
            stroke-width: 2px;
        }}
        .node:hover {{
            stroke: #ff6b6b;
            stroke-width: 3px;
        }}
        .link {{
            stroke: #999;
            stroke-opacity: 0.6;
        }}
        .link.highlighted {{
            stroke: #ff6b6b;
            stroke-opacity: 1;
            stroke-width: 3px;
        }}
        .label {{
            font-size: 11px;
            font-weight: bold;
            pointer-events: none;
            text-shadow: 0 1px 2px white, 0 -1px 2px white, 1px 0 2px white, -1px 0 2px white;
        }}
        #info {{
            position: fixed;
            top: 20px;
            right: 20px;
            background: white;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            max-width: 300px;
            display: none;
        }}
        #controls {{
            margin-bottom: 15px;
            padding: 10px;
            background: #f9f9f9;
            border-radius: 5px;
        }}
        button {{
            margin: 5px;
            padding: 8px 15px;
            background: #4CAF50;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
        }}
        button:hover {{
            background: #45a049;
        }}
        h2 {{
            margin-top: 0;
            color: #333;
        }}
    </style>
</head>
<body>
    <div id="container">
        <h2>Interactive Keyword Co-occurrence Network</h2>
        <div id="controls">
            <button onclick="resetZoom()">Reset View</button>
            <button onclick="toggleLabels()">Toggle Labels</button>
            <span style="margin-left: 20px;">Zoom: Mouse wheel | Pan: Click & Drag | Hover nodes to explore</span>
        </div>
        <svg id="network" width="1400" height="900"></svg>
    </div>
    <div id="info"></div>

    <script>
        const nodes = {nodes_data};
        const links = {edges_data};

        const width = 1400;
        const height = 900;

        const svg = d3.select("#network");
        const g = svg.append("g");

        // Zoom behavior
        const zoom = d3.zoom()
            .scaleExtent([0.1, 10])
            .on("zoom", (event) => {{
                g.attr("transform", event.transform);
            }});

        svg.call(zoom);

        // Color scale for centrality
        const colorScale = d3.scaleSequential(d3.interpolatePlasma)
            .domain([0, d3.max(nodes, d => d.centrality)]);

        // Size scale for frequency
        const sizeScale = d3.scaleSqrt()
            .domain([0, d3.max(nodes, d => d.frequency)])
            .range([5, 30]);

        // Create links
        const link = g.append("g")
            .selectAll("line")
            .data(links)
            .join("line")
            .attr("class", "link")
            .attr("stroke-width", d => Math.sqrt(d.weight));

        // Create nodes
        const node = g.append("g")
            .selectAll("circle")
            .data(nodes)
            .join("circle")
            .attr("class", "node")
            .attr("r", d => sizeScale(d.frequency))
            .attr("fill", d => colorScale(d.centrality))
            .on("mouseover", handleMouseOver)
            .on("mouseout", handleMouseOut);

        // Create labels
        const label = g.append("g")
            .selectAll("text")
            .data(nodes)
            .join("text")
            .attr("class", "label")
            .attr("text-anchor", "middle")
            .attr("dy", "0.35em")
            .text(d => d.label.length > 20 ? d.label.substring(0, 18) + '...' : d.label);

        // Initial positions
        updatePositions();

        function updatePositions() {{
            node
                .attr("cx", d => d.x)
                .attr("cy", d => d.y);

            label
                .attr("x", d => d.x)
                .attr("y", d => d.y);

            link
                .attr("x1", d => nodes.find(n => n.id === d.source).x)
                .attr("y1", d => nodes.find(n => n.id === d.source).y)
                .attr("x2", d => nodes.find(n => n.id === d.target).x)
                .attr("y2", d => nodes.find(n => n.id === d.target).y);
        }}

        function handleMouseOver(event, d) {{
            const infoBox = d3.select("#info");
            infoBox.style("display", "block")
                .html(`
                    <h3>${{d.label}}</h3>
                    <p><strong>Frequency:</strong> ${{d.frequency}}</p>
                    <p><strong>Centrality:</strong> ${{d.centrality.toFixed(4)}}</p>
                    <p><strong>Degree:</strong> ${{d.degree.toFixed(4)}}</p>
                    <p><strong>Connections:</strong> ${{links.filter(l => 
                        l.source === d.id || l.target === d.id).length}}</p>
                `);

            // Highlight connected nodes and edges
            const connectedLinks = links.filter(l => 
                l.source === d.id || l.target === d.id);

            link.classed("highlighted", l => 
                l.source === d.id || l.target === d.id);

            node.style("opacity", n => {{
                if (n.id === d.id) return 1;
                const isConnected = connectedLinks.some(l => 
                    l.source === n.id || l.target === n.id);
                return isConnected ? 1 : 0.2;
            }});

            label.style("opacity", n => {{
                if (n.id === d.id) return 1;
                const isConnected = connectedLinks.some(l => 
                    l.source === n.id || l.target === n.id);
                return isConnected ? 1 : 0.2;
            }});
        }}

        function handleMouseOut() {{
            d3.select("#info").style("display", "none");
            link.classed("highlighted", false);
            node.style("opacity", 1);
            label.style("opacity", 1);
        }}

        function resetZoom() {{
            svg.transition().duration(750).call(
                zoom.transform,
                d3.zoomIdentity
            );
        }}

        let labelsVisible = true;
        function toggleLabels() {{
            labelsVisible = !labelsVisible;
            label.style("display", labelsVisible ? "block" : "none");
        }}

        // Center the view
        const bounds = g.node().getBBox();
        const fullWidth = bounds.width;
        const fullHeight = bounds.height;
        const midX = bounds.x + fullWidth / 2;
        const midY = bounds.y + fullHeight / 2;

        const scale = 0.8 / Math.max(fullWidth / width, fullHeight / height);
        const translate = [width / 2 - scale * midX, height / 2 - scale * midY];

        svg.call(zoom.transform, d3.zoomIdentity
            .translate(translate[0], translate[1])
            .scale(scale));
    </script>
</body>
</html>
"""

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content.replace('{nodes_data}', str(nodes_data).replace("'", '"'))
                    .replace('{edges_data}', str(edges_data).replace("'", '"')))

        print(f"Interactive network saved to {output_file}")
        print("Open this file in a web browser to explore the network interactively!")

    def visualize_temporal_trends(self, figsize=(14, 6), output_file='temporal_trends.png'):
        """Visualize publication trends over time"""
        if not self.years:
            print("No year data available")
            return

        year_counts = Counter(self.years)
        years = sorted(year_counts.keys())
        counts = [year_counts[y] for y in years]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Publication trend
        ax1.bar(years, counts, color='steelblue', alpha=0.7)
        ax1.set_xlabel('Year', fontsize=12)
        ax1.set_ylabel('Number of Publications', fontsize=12)
        ax1.set_title('Publication Trend Over Time', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)

        # Cumulative publications
        cumulative = np.cumsum(counts)
        ax2.plot(years, cumulative, color='darkgreen', linewidth=2, marker='o')
        ax2.fill_between(years, cumulative, alpha=0.3, color='green')
        ax2.set_xlabel('Year', fontsize=12)
        ax2.set_ylabel('Cumulative Publications', fontsize=12)
        ax2.set_title('Cumulative Publications', fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Temporal trends saved to {output_file}")
        plt.show()

    def visualize_keyword_cloud(self, top_n=50, figsize=(12, 8), output_file='keyword_frequency.png'):
        """Visualize keyword frequency"""
        if not self.keywords:
            print("No keywords available")
            return

        kw_counter = Counter([k.lower().strip() for k in self.keywords if len(k) > 2])
        top_kw = kw_counter.most_common(top_n)

        keywords, frequencies = zip(*top_kw)

        plt.figure(figsize=figsize)
        colors = plt.cm.viridis(np.linspace(0, 1, len(keywords)))

        plt.barh(range(len(keywords)), frequencies, color=colors)
        plt.yticks(range(len(keywords)), keywords, fontsize=9)
        plt.xlabel('Frequency', fontsize=12)
        plt.title(f'Top {top_n} Keywords by Frequency', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Keyword frequency visualization saved to {output_file}")
        plt.show()

    def generate_report(self):
        """Generate summary statistics report"""
        print("\n" + "=" * 60)
        print("SCIENTOMETRICS ANALYSIS REPORT")
        print("=" * 60)
        print(f"\nTotal References: {len(self.references)}")
        print(f"Total Keywords: {len(self.keywords)}")
        print(f"Unique Keywords: {len(set(k.lower() for k in self.keywords))}")

        if self.years:
            print(f"\nYear Range: {min(self.years)} - {max(self.years)}")

        if self.citations:
            print(f"\nCitation Statistics:")
            print(f"  Total Citations: {sum(self.citations)}")
            print(f"  Average Citations: {np.mean(self.citations):.2f}")
            print(f"  Max Citations: {max(self.citations)}")

        if self.authors:
            all_authors = []
            for auth_list in self.authors:
                if isinstance(auth_list, str):
                    all_authors.extend([a.strip() for a in auth_list.split(';')])
            author_counter = Counter(all_authors)
            print(f"\nTop 10 Authors:")
            for author, count in author_counter.most_common(10):
                print(f"  {author}: {count} publications")


# Example usage
if __name__ == "__main__":
    # Initialize analyzer for your specific file naming pattern
    analyzer = ScientometricsAnalyzer(file_pattern="download {}-{}.txt")

    # Read files from your directory
    # Files: download 1001-1500.txt, download 1501-2000.txt, ... until 9288
    # NOTE: Update this path to your actual data directory
    data_directory = "data"

    print("Starting to read files from:", data_directory)
    print("Expected files: download 1001-1500.txt through download 8789-9288.txt")
    print("(Files in increments of 500, starting from 1001)")

    # Read all files from 1001 to 9288 in steps of 499 (to match 1001-1500 pattern)
    analyzer.read_files(start=1001, end=9288, step=499, directory=data_directory)

    # Generate comprehensive report
    analyzer.generate_report()

    # Analyze keywords
    print("\n" + "=" * 60)
    print("KEYWORD ANALYSIS")
    print("=" * 60)
    keyword_counts = analyzer.analyze_keywords(top_n=50)

    # Topic modeling
    print("\n" + "=" * 60)
    print("TOPIC MODELING")
    print("=" * 60)
    lda_model, vectorizer, topics = analyzer.topic_modeling(n_topics=8, n_words=15)

    # Create and visualize keyword network
    print("\n" + "=" * 60)
    print("KEYWORD NETWORK ANALYSIS")
    print("=" * 60)
    keyword_network = analyzer.create_keyword_network(min_cooccurrence=8, top_n=50)
    if keyword_network:
        # Try different layouts for best visualization
        print("\nGenerating network visualization with optimized layout...")
        analyzer.visualize_keyword_network(keyword_network,
                                           figsize=(24, 20),
                                           layout='kamada',  # Better spacing algorithm
                                           show_edge_labels=True,
                                           output_file='output/keyword_network_platformcite.png')

        # Also create an interactive HTML version for exploration
        analyzer.create_interactive_network(keyword_network,
                                            output_file='output/keyword_network_interactive.html')

    # Visualize temporal trends
    print("\n" + "=" * 60)
    print("TEMPORAL TRENDS")
    print("=" * 60)
    analyzer.visualize_temporal_trends(output_file='temporal_trends_platformcite.png')

    # Visualize keyword frequency
    print("\n" + "=" * 60)
    print("KEYWORD FREQUENCY VISUALIZATION")
    print("=" * 60)
    analyzer.visualize_keyword_cloud(top_n=50,
                                     output_file='output/keyword_frequency_platformcite.png')

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)
    print("\nGenerated visualizations:")
    print("  - keyword_network_platformcite.png")
    print("  - temporal_trends_platformcite.png")
    print("  - keyword_frequency_platformcite.png")
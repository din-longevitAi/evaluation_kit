
<script>
// Plotly Container Diagnostic Script
(function() {
    console.log('=== Plotly Container Diagnostic ===');
    
    // Find all Plotly graphs
    const plotlyDivs = document.querySelectorAll('.plotly-graph-div');
    console.log(`Found ${plotlyDivs.length} Plotly graphs`);
    
    plotlyDivs.forEach((div, index) => {
        const id = div.id;
        const rect = div.getBoundingClientRect();
        const parent = div.parentElement;
        const parentRect = parent.getBoundingClientRect();
        
        console.log(`Graph ${index + 1}:`, {
            id: id,
            dimensions: `${rect.width}x${rect.height}`,
            parentDimensions: `${parentRect.width}x${parentRect.height}`,
            visible: rect.width > 0 && rect.height > 0,
            hasData: div.data ? 'Yes' : 'No',
            layout: div.layout ? 'Yes' : 'No'
        });
        
        // Check for common issues
        if (rect.width === 0 || rect.height === 0) {
            console.warn(`⚠️ Graph ${id} has zero dimensions!`);
        }
        
        if (!div.data) {
            console.error(`❌ Graph ${id} has no data!`);
        }
        
        // Check if Plotly object exists
        if (typeof Plotly === 'undefined') {
            console.error('❌ Plotly library not loaded!');
        }
    });
    
    // Check for ID conflicts
    const allIds = Array.from(plotlyDivs).map(div => div.id);
    const duplicates = allIds.filter((id, index) => allIds.indexOf(id) !== index);
    
    if (duplicates.length > 0) {
        console.error('❌ Duplicate Plotly IDs found:', duplicates);
    }
    
    console.log('=== End Diagnostic ===');
})();
</script>

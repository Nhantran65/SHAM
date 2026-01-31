#!/bin/bash
# SHAM Legacy Cleanup Script
# Safely removes/archives old code and data after migration
#
# Usage:
#   bash scripts/cleanup_legacy.sh --dry-run   # Preview changes
#   bash scripts/cleanup_legacy.sh             # Execute cleanup

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

DRY_RUN=false
TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
BACKUP_DIR="archive/backup_${TIMESTAMP}"

# Parse arguments
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo -e "${YELLOW}[DRY RUN MODE - No changes will be made]${NC}\n"
fi

echo "======================================================================"
echo "  SHAM Project - Legacy Code Cleanup"
echo "======================================================================"
echo ""

# Function to check if directory exists and has content
check_dir() {
    local dir=$1
    if [ -d "$dir" ]; then
        local size=$(du -sh "$dir" 2>/dev/null | cut -f1)
        echo -e "${GREEN}✓${NC} Found: $dir ($size)"
        return 0
    else
        echo -e "${RED}✗${NC} Not found: $dir"
        return 1
    fi
}

# Function to verify new data exists
verify_migration() {
    echo "Step 1: Verifying new data structure..."
    echo "----------------------------------------"
    
    local all_good=true
    
    # Check new directories exist
    check_dir "datasets/brain_stroke" || all_good=false
    check_dir "src" || all_good=false
    check_dir "configs" || all_good=false
    check_dir "weights/convnext_base" || all_good=false
    
    echo ""
    
    if [ "$all_good" = false ]; then
        echo -e "${RED}ERROR: New structure incomplete. Aborting cleanup.${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}✓ New structure verified${NC}\n"
}

# Function to list what will be moved
list_cleanup_items() {
    echo "Step 2: Items to be archived/removed..."
    echo "----------------------------------------"
    
    echo -e "\n${YELLOW}Directories (will move to $BACKUP_DIR):${NC}"
    check_dir "processed_data" && echo "  → processed_data/ (2.4G - duplicated in datasets/brain_stroke/processed/)"
    check_dir "dataset" && echo "  → dataset/ (1.5G - duplicated in datasets/brain_stroke/)"
    check_dir "xai_visualizations" && echo "  → xai_visualizations/ (9.2M - old XAI outputs)"
    
    echo -e "\n${YELLOW}Result directories (will move to $BACKUP_DIR):${NC}"
    check_dir "results/evaluation_results" && echo "  → results/evaluation_results/ (980K)"
    check_dir "results/fidelity_faithfulness" && echo "  → results/fidelity_faithfulness/"
    check_dir "results/focus_score" && echo "  → results/focus_score/"
    check_dir "results/grad_shap_iou_clip" && echo "  → results/grad_shap_iou_clip/"
    
    echo -e "\n${YELLOW}Root Python files (will move to archive/old_scripts/):${NC}"
    [ -f "data_loader.py" ] && echo "  → data_loader.py"
    [ -f "evaluate.py" ] && echo "  → evaluate.py"
    [ -f "prepare_dataset.py" ] && echo "  → prepare_dataset.py"
    [ -f "train.py" ] && echo "  → train.py (keeping as reference)"
    
    echo ""
}

# Function to perform cleanup
perform_cleanup() {
    echo "Step 3: Performing cleanup..."
    echo "----------------------------------------"
    
    if [ "$DRY_RUN" = true ]; then
        echo -e "${YELLOW}[DRY RUN] Would create: $BACKUP_DIR${NC}"
    else
        mkdir -p "$BACKUP_DIR"
        mkdir -p "archive/old_scripts"
        echo -e "${GREEN}Created backup directory: $BACKUP_DIR${NC}"
    fi
    
    # Move large data directories
    for dir in "processed_data" "dataset" "xai_visualizations"; do
        if [ -d "$dir" ]; then
            if [ "$DRY_RUN" = true ]; then
                echo -e "${YELLOW}[DRY RUN] Would move: $dir → $BACKUP_DIR/$dir${NC}"
            else
                mv "$dir" "$BACKUP_DIR/"
                echo -e "${GREEN}✓${NC} Moved: $dir → $BACKUP_DIR/$dir"
            fi
        fi
    done
    
    # Move old result directories
    for dir in "results/evaluation_results" "results/fidelity_faithfulness" "results/focus_score" "results/grad_shap_iou_clip"; do
        if [ -d "$dir" ]; then
            if [ "$DRY_RUN" = true ]; then
                echo -e "${YELLOW}[DRY RUN] Would move: $dir → $BACKUP_DIR/$(basename $dir)${NC}"
            else
                mv "$dir" "$BACKUP_DIR/"
                echo -e "${GREEN}✓${NC} Moved: $dir → $BACKUP_DIR/$(basename $dir)"
            fi
        fi
    done
    
    # Move root Python files
    for file in "data_loader.py" "evaluate.py" "prepare_dataset.py"; do
        if [ -f "$file" ]; then
            if [ "$DRY_RUN" = true ]; then
                echo -e "${YELLOW}[DRY RUN] Would move: $file → archive/old_scripts/$file${NC}"
            else
                mv "$file" "archive/old_scripts/"
                echo -e "${GREEN}✓${NC} Moved: $file → archive/old_scripts/$file"
            fi
        fi
    done
    
    echo ""
}

# Function to generate cleanup report
generate_report() {
    echo "Step 4: Generating cleanup report..."
    echo "----------------------------------------"
    
    local report_file="CLEANUP_REPORT_${TIMESTAMP}.md"
    
    if [ "$DRY_RUN" = true ]; then
        echo -e "${YELLOW}[DRY RUN] Would generate: $report_file${NC}"
        return
    fi
    
    cat > "$report_file" << EOF
# Cleanup Report - ${TIMESTAMP}

## Actions Taken

### Archived Directories
- \`processed_data/\` → \`$BACKUP_DIR/processed_data/\`
- \`dataset/\` → \`$BACKUP_DIR/dataset/\`
- \`xai_visualizations/\` → \`$BACKUP_DIR/xai_visualizations/\`

### Archived Results
- \`results/evaluation_results/\` → \`$BACKUP_DIR/evaluation_results/\`
- \`results/fidelity_faithfulness/\` → \`$BACKUP_DIR/fidelity_faithfulness/\`
- \`results/focus_score/\` → \`$BACKUP_DIR/focus_score/\`
- \`results/grad_shap_iou_clip/\` → \`$BACKUP_DIR/grad_shap_iou_clip/\`

### Archived Scripts
- \`data_loader.py\` → \`archive/old_scripts/data_loader.py\`
- \`evaluate.py\` → \`archive/old_scripts/evaluate.py\`
- \`prepare_dataset.py\` → \`archive/old_scripts/prepare_dataset.py\`

## Disk Space Saved

\`\`\`bash
# Check backup size
du -sh $BACKUP_DIR

# Total project size after cleanup
du -sh .
\`\`\`

## Rollback Instructions

If you need to restore any files:

\`\`\`bash
# Restore specific directory
cp -r $BACKUP_DIR/processed_data/ .

# Restore all
cp -r $BACKUP_DIR/* .
\`\`\`

## Permanent Deletion

After verifying new system works (1-2 weeks):

\`\`\`bash
rm -rf $BACKUP_DIR
\`\`\`

---
**Cleanup Date**: ${TIMESTAMP}  
**Script**: scripts/cleanup_legacy.sh
EOF

    echo -e "${GREEN}✓${NC} Generated: $report_file"
    echo ""
}

# Function to show summary
show_summary() {
    echo "======================================================================"
    echo "  Summary"
    echo "======================================================================"
    
    if [ "$DRY_RUN" = true ]; then
        echo -e "${YELLOW}DRY RUN completed - no changes made${NC}"
        echo ""
        echo "To execute cleanup, run:"
        echo "  bash scripts/cleanup_legacy.sh"
    else
        echo -e "${GREEN}✓ Cleanup completed successfully${NC}"
        echo ""
        echo "Backup location: $BACKUP_DIR"
        echo "Disk space saved: ~4GB"
        echo ""
        echo "Next steps:"
        echo "  1. Verify new system works for 1-2 weeks"
        echo "  2. Delete backup: rm -rf $BACKUP_DIR"
    fi
    
    echo ""
}

# Main execution
main() {
    verify_migration
    list_cleanup_items
    
    if [ "$DRY_RUN" = false ]; then
        echo -e "${YELLOW}⚠ This will move ~4GB of data to archive/${NC}"
        read -p "Continue? (y/N) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Cleanup cancelled."
            exit 0
        fi
        echo ""
    fi
    
    perform_cleanup
    generate_report
    show_summary
}

# Run main
main

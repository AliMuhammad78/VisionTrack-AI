
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

HTML_PATH = ROOT / "frontend/models.html"
BACKUP_PATH = ROOT / "frontend/models.html.bak"

html = HTML_PATH.read_text(encoding="utf-8")


def replace_once(old, new):

    global html

    if old not in html:
        raise RuntimeError(f"Expected content not found:\n{old}")

    html = html.replace(old, new, 1)


if 'id="testing-panel"' in html:
    raise RuntimeError("Model Lab has already been updated.")


# ==========================================
# 1. UPDATE OVERVIEW STATISTICS
# ==========================================

replace_once(
    'data-count="406">406',
    'data-count="506">506'
)

replace_once(
    'data-count="2168">2,168',
    'data-count="3281">3,281'
)

replace_once(
    "Extracted video frames",
    "Training, validation and test frames"
)


# ==========================================
# 2. UPDATE DATASET DONUT CHART
# ==========================================

replace_once(
    """#14b8a6 0% 75.3695%,
        #38bdf8 75.3695% 100%""",
    """#14b8a6 0% 60.4743%,
        #38bdf8 60.4743% 80.2372%,
        #a78bfa 80.2372% 100%"""
)

replace_once(
    "<strong>406</strong>",
    "<strong>506</strong>"
)

replace_once(
    "306 training images and 100 validation images",
    "306 training, 100 validation and 100 test images"
)

replace_once(
    "306 · 75.37%",
    "306 · 60.47%"
)

replace_once(
    "100 · 24.63%",
    "100 · 19.76%"
)

replace_once(
    """Frames extracted from seven video sources
                    and separated by source video.""",
    """506 frames extracted from 13 video sources.
                    Training, validation and testing datasets
                    are separated by source video."""
)

replace_once(
    """<strong>100 · 19.76%</strong>

                        </div>""",
    """<strong>100 · 19.76%</strong>

                        </div>

                        <div class="legend-row">

                            <span>
                                <i class="dot purple-dot"></i>
                                Testing Video Frames
                            </span>

                            <strong>100 · 19.76%</strong>

                        </div>"""
)


# ==========================================
# 3. UPDATE ANNOTATION STATISTICS
# ==========================================

start = html.index("<h2>Annotation statistics</h2>")
end = html.index("</table>", start) + len("</table>")

section = html[start:end]

section = section.replace(
    "<th>Val</th>",
    "<th>Val</th><th>Test</th>"
)

test_values = {
    "Video Frames": "100",
    "Person boxes": "1,113",
    "Empty labels": "2",
    "Missing labels": "0",
    "Invalid labels": "0",
    "Classes": "1",
}

for metric, value in test_values.items():

    pattern = (
        r"(<tr>\s*<td>"
        + re.escape(metric)
        + r"</td>.*?)(</tr>)"
    )

    section, count = re.subn(
        pattern,
        lambda m: (
            m.group(1)
            + f"<td>{value}</td>\n"
            + m.group(2)
        ),
        section,
        count=1,
        flags=re.DOTALL
    )

    if count != 1:
        raise RuntimeError(
            f"Annotation metric not found: {metric}"
        )

html = html[:start] + section + html[end:]

replace_once(
    """Seven pedestrian video clips collected
                     for custom model fine-tuning.""".replace(
        "                     ", "                    "
    ),
    """Seven videos collected for training and validation.
                    Six additional videos collected for testing."""
)

replace_once(
    """Training and validation annotations
                    reviewed using MakeSense AI.""",
    """Training, validation and test annotations
                    reviewed using MakeSense AI."""
)


# ==========================================
# 4. ADD TESTING TAB
# ==========================================

testing_button = """
        <button class="tab"
                id="tab-testing"
                role="tab"
                aria-controls="testing-panel"
                aria-selected="false"
                tabindex="-1"
                data-tab="testing">
            Independent Testing
        </button>

"""

replace_once(
    '        <button class="tab"\n                id="tab-findings"',
    testing_button
    + '        <button class="tab"\n                id="tab-findings"'
)


# ==========================================
# 5. CREATE TESTING PANEL
# ==========================================

testing_metrics = [
    ("Precision", 94.15, 72.21, -21.95),
    ("Recall", 91.11, 71.61, -19.50),
    ("F1-score", 92.60, 71.91, -20.70),
    ("mAP50", 97.28, 79.35, -17.93),
    ("mAP50-95", 91.49, 56.39, -35.10),
]

validation_metrics = [
    ("Precision", 93.95, 94.77, 94.15, 72.21),
    ("Recall", 95.58, 86.28, 91.11, 71.61),
    ("mAP50", 98.92, 95.21, 97.28, 79.35),
    ("mAP50-95", 96.53, 75.38, 91.49, 56.39),
]

metric_rows = ""

for metric, pre, fine, change in testing_metrics:

    metric_rows += f"""
        <tr>
            <td>{metric}</td>
            <td class="highlight">{pre:.2f}%</td>
            <td>{fine:.2f}%</td>
            <td class="negative">{change:+.2f}</td>
        </tr>
    """


validation_rows = ""

for metric, pv, fv, pt, ft in validation_metrics:

    validation_rows += f"""
        <tr>
            <td>{metric}</td>
            <td>{pv:.2f}%</td>
            <td class="highlight">{pt:.2f}%</td>
            <td>{fv:.2f}%</td>
            <td>{ft:.2f}%</td>
        </tr>
    """


testing_panel = f"""

<section id="testing-panel"
         class="tab-panel"
         role="tabpanel"
         aria-labelledby="tab-testing"
         hidden>

    <!-- TESTING OVERVIEW -->

    <div class="section-heading">

        <div class="eyebrow">
            Held-out dataset evaluation
        </div>

        <h2>Independent model testing</h2>

        <p>
            Both models evaluated on 100 images
            extracted from six additional videos
            not used during fine-tuning.
        </p>

    </div>

    <div class="metrics">

        <article class="metric">
            <span>Test Images</span>
            <strong>100</strong>
            <small>Held-out image dataset</small>
        </article>

        <article class="metric">
            <span>Test Video Sources</span>
            <strong>6</strong>
            <small>Different pedestrian scenes</small>
        </article>

        <article class="metric">
            <span>Person Annotations</span>
            <strong>1,113</strong>
            <small>Bounding-box instances</small>
        </article>

        <article class="metric">
            <span>Best Test mAP50</span>
            <strong>97.28%</strong>
            <small>Pretrained YOLO26n</small>
        </article>

    </div>


    <!-- TEST DATASET AND CONFIGURATION -->

    <div class="grid-two">

        <article class="panel">

            <div class="eyebrow">Test dataset</div>

            <h2>Source distribution</h2>

            <p class="description">
                Uniform frame sampling from six
                additional video sources.
            </p>

            <div class="table-scroll">

                <table>

                    <thead>
                        <tr>
                            <th>Video source</th>
                            <th>Test images</th>
                        </tr>
                    </thead>

                    <tbody>
                        <tr><td>fgh-1.mp4</td><td>20</td></tr>
                        <tr><td>fgh-2.mp4</td><td>15</td></tr>
                        <tr><td>fgh-3.mp4</td><td>20</td></tr>
                        <tr><td>fgh-4.mp4</td><td>15</td></tr>
                        <tr><td>fgh-5.mp4</td><td>15</td></tr>
                        <tr><td>fgh-6.mp4</td><td>15</td></tr>

                        <tr>
                            <td><strong>Total</strong></td>
                            <td><strong>100</strong></td>
                        </tr>
                    </tbody>

                </table>

            </div>

            <p class="graph-caption">
                98 images contain person annotations,
                while two have empty annotations.
                Fourteen annotation files differ from
                the original automatic labels after review.
            </p>

        </article>


        <article class="panel">

            <div class="eyebrow">Evaluation settings</div>

            <h2>Testing configuration</h2>

            <p class="description">
                Matching settings applied to both models.
                Model weights remain unchanged.
            </p>

            <div class="config-list">

                <div class="config-row">
                    <span>Dataset split</span>
                    <strong>Test</strong>
                </div>

                <div class="config-row">
                    <span>Target class</span>
                    <strong>Person (0)</strong>
                </div>

                <div class="config-row">
                    <span>Image size</span>
                    <strong>640 × 640</strong>
                </div>

                <div class="config-row">
                    <span>Batch size</span>
                    <strong>8</strong>
                </div>

                <div class="config-row">
                    <span>Confidence threshold</span>
                    <strong>0.001</strong>
                </div>

                <div class="config-row">
                    <span>Configured IoU threshold</span>
                    <strong>0.70</strong>
                </div>

                <div class="config-row">
                    <span>GPU</span>
                    <strong>RTX 5050 Laptop</strong>
                </div>

                <div class="config-row">
                    <span>CUDA</span>
                    <strong>13.2</strong>
                </div>

                <div class="config-row">
                    <span>Weight updates</span>
                    <strong class="positive">None</strong>
                </div>

            </div>

        </article>

    </div>


    <!-- TEST MODEL COMPARISON -->

    <div class="section-heading">

        <div class="eyebrow">Test performance</div>

        <h2>Pretrained vs fine-tuned</h2>

        <p>
            Person detection metrics measured on
            the same held-out test dataset.
        </p>

    </div>

    <article class="panel">

        <h2>Detection performance comparison</h2>

        <div class="chart-legend">

            <span>
                <i class="dot blue-dot"></i>
                Pretrained YOLO26n
            </span>

            <span>
                <i class="dot purple-dot"></i>
                Fine-tuned YOLO26n
            </span>

        </div>

        <div id="testing-chart"></div>

        <div class="chart-scale">
            <span>0%</span>
            <span>25%</span>
            <span>50%</span>
            <span>75%</span>
            <span>100%</span>
        </div>

        <p class="graph-caption">
            Higher values represent better measured
            person detection performance.
        </p>

    </article>


    <div class="section-heading">
        <h2>Detailed testing results</h2>
    </div>

    <article class="panel">

        <div class="table-scroll">

            <table>

                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Pretrained</th>
                        <th>Fine-tuned</th>
                        <th>Change (pp)</th>
                    </tr>
                </thead>

                <tbody>
                    {metric_rows}
                </tbody>

            </table>

        </div>

        <p class="graph-caption">
            Change = fine-tuned minus pretrained.
            Values are taken from the actual
            testing script output.
        </p>

    </article>


    <!-- VALIDATION VS TESTING -->

    <div class="section-heading">

        <div class="eyebrow">
            Generalization analysis
        </div>

        <h2>Validation vs testing</h2>

        <p>
            Comparing previously measured validation
            performance with held-out test performance.
        </p>

    </div>

    <article class="panel">

        <div class="table-scroll">

            <table>

                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Pretrained Val</th>
                        <th>Pretrained Test</th>
                        <th>Fine-tuned Val</th>
                        <th>Fine-tuned Test</th>
                    </tr>
                </thead>

                <tbody>
                    {validation_rows}
                </tbody>

            </table>

        </div>

        <div class="finding warning"
             style="margin-top: 25px;">

            <h3>Generalization gap</h3>

            <p>
                The pretrained model retained strong
                performance on the test dataset.
                The fine-tuned model experienced
                a larger decline, suggesting limited
                generalization to the new video scenes.
            </p>

        </div>

    </article>


    <!-- INFERENCE SPEED -->

    <div class="section-heading">

        <h2>Inference performance</h2>

        <p>
            Average processing time per image
            reported during test evaluation.
        </p>

    </div>

    <article class="panel">

        <div class="table-scroll">

            <table>

                <thead>
                    <tr>
                        <th>Processing stage</th>
                        <th>Pretrained</th>
                        <th>Fine-tuned</th>
                    </tr>
                </thead>

                <tbody>

                    <tr>
                        <td>Preprocessing</td>
                        <td>0.9 ms</td>
                        <td>0.7 ms</td>
                    </tr>

                    <tr>
                        <td>Inference</td>
                        <td>7.6 ms</td>
                        <td>5.3 ms</td>
                    </tr>

                    <tr>
                        <td>Postprocessing</td>
                        <td>6.4 ms</td>
                        <td>3.5 ms</td>
                    </tr>

                    <tr>
                        <td>Total reported stages</td>
                        <td>14.9 ms</td>
                        <td class="positive">9.5 ms</td>
                    </tr>

                    <tr>
                        <td>Model parameters</td>
                        <td>2,408,932</td>
                        <td>2,389,735</td>
                    </tr>

                    <tr>
                        <td>Computational complexity</td>
                        <td>5.5 GFLOPs</td>
                        <td>5.4 GFLOPs</td>
                    </tr>

                </tbody>

            </table>

        </div>

        <p class="graph-caption">
            The fine-tuned model was faster during
            this evaluation but had lower detection
            performance. These timings exclude the
            complete video tracking and counting pipeline.
        </p>

    </article>


    <!-- EVALUATION GRAPH GALLERY -->

    <div class="section-heading">

        <div class="eyebrow">
            Actual experimental evidence
        </div>

        <h2>Testing graphs and confusion matrices</h2>

        <p>
            Original plots generated by Ultralytics
            during test evaluation. Select a graph
            to compare both models.
        </p>

    </div>

    <article class="panel">

        <div class="test-graph-toolbar">

            <label for="test-graph-select">
                Evaluation visualization
            </label>

            <select id="test-graph-select">

                <option value="confusion_matrix.png">
                    Confusion Matrix
                </option>

                <option value="confusion_matrix_normalized.png">
                    Normalized Confusion Matrix
                </option>

                <option value="BoxPR_curve.png">
                    Precision-Recall Curve
                </option>

                <option value="BoxF1_curve.png">
                    F1-Confidence Curve
                </option>

                <option value="BoxP_curve.png">
                    Precision-Confidence Curve
                </option>

                <option value="BoxR_curve.png">
                    Recall-Confidence Curve
                </option>

            </select>

        </div>

        <div class="grid-two">

            <div>

                <h3 class="test-image-title">
                    Pretrained YOLO26n
                </h3>

                <img id="pretrained-test-graph"
                     class="training-image zoomable"
                     alt="Pretrained model test evaluation graph"
                     tabindex="0"
                     loading="lazy">

            </div>

            <div>

                <h3 class="test-image-title">
                    Fine-tuned YOLO26n
                </h3>

                <img id="finetuned-test-graph"
                     class="training-image zoomable"
                     alt="Fine-tuned model test evaluation graph"
                     tabindex="0"
                     loading="lazy">

            </div>

        </div>

        <p id="test-graph-description"
           class="graph-caption"></p>

    </article>


    <!-- TEST PREDICTIONS -->

    <div class="section-heading">

        <h2>Ground truth and model predictions</h2>

        <p>
            Visual comparison between the reference
            annotations and actual model detections.
        </p>

    </div>

    <article class="panel">

        <div class="test-graph-toolbar">

            <label for="test-batch-select">
                Evaluation batch
            </label>

            <select id="test-batch-select">
                <option value="0">Batch 1</option>
                <option value="1">Batch 2</option>
                <option value="2">Batch 3</option>
            </select>

        </div>

        <h3 class="test-image-title">
            Reference annotations
        </h3>

        <img id="test-ground-truth"
             class="training-image zoomable"
             alt="Reference test image annotations"
             tabindex="0"
             loading="lazy">

        <div class="grid-two"
             style="margin-top: 25px;">

            <div>

                <h3 class="test-image-title">
                    Pretrained predictions
                </h3>

                <img id="pretrained-test-predictions"
                     class="training-image zoomable"
                     alt="Pretrained model predictions"
                     tabindex="0"
                     loading="lazy">

            </div>

            <div>

                <h3 class="test-image-title">
                    Fine-tuned predictions
                </h3>

                <img id="finetuned-test-predictions"
                     class="training-image zoomable"
                     alt="Fine-tuned model predictions"
                     tabindex="0"
                     loading="lazy">

            </div>

        </div>

        <p class="graph-caption">
            Ultralytics uses the val_batch filename
            convention even when evaluating the test split.
            These images were generated during test evaluation.
        </p>

    </article>


    <!-- TESTING CONCLUSION -->

    <div class="section-heading">

        <h2>Testing conclusions</h2>

    </div>

    <article class="panel">

        <div class="finding">

            <h3>Stronger pretrained performance</h3>

            <p>
                Pretrained YOLO26n achieved higher
                precision, recall, F1-score, mAP50
                and mAP50-95 on the test dataset.
            </p>

        </div>

        <div class="finding warning">

            <h3>Limited fine-tuned generalization</h3>

            <p>
                Limited training diversity and possible
                overfitting may explain the performance
                difference. These causes require further
                controlled experiments to establish.
            </p>

        </div>

        <div class="finding purple">

            <h3>Annotation limitation</h3>

            <p>
                Test labels were initially generated
                using pretrained YOLO26n and manually
                reviewed using MakeSense AI. Remaining
                annotation bias may favour the pretrained
                model.
            </p>

        </div>

        <div class="finding">

            <h3>Scope of testing</h3>

            <p>
                These results evaluate person detection,
                not tracking identity accuracy or
                entry-exit counting accuracy.
                Application-level counting requires
                separately verified crossing events.
            </p>

        </div>

    </article>

</section>

"""

replace_once(
    '<section id="findings-panel"',
    testing_panel + '<section id="findings-panel"'
)


# ==========================================
# 6. ADD TESTING CSS
# ==========================================

testing_css = """

/* ==============================
   INDEPENDENT TESTING
============================== */

.test-graph-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 15px;
    padding: 16px;
    background: var(--surface-dark);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 25px;
}

.test-graph-toolbar label {
    color: var(--muted);
    font-size: 14px;
    font-weight: 600;
}

.test-graph-toolbar select {
    padding: 11px 15px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font: inherit;
    font-size: 14px;
    cursor: pointer;
    max-width: 100%;
}

.test-graph-toolbar select:focus {
    outline: 2px solid var(--primary);
    outline-offset: 2px;
}

.test-image-title {
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 15px;
}

.zoomable {
    cursor: zoom-in;
    transition: box-shadow 0.25s;
}

.zoomable:hover {
    box-shadow: 0 0 0 2px var(--primary);
}

#testing-panel .panel {
    margin-bottom: 10px;
}

@media (max-width: 650px) {

    .test-graph-toolbar {
        align-items: stretch;
        flex-direction: column;
    }

    .test-graph-toolbar select {
        width: 100%;
    }
}

"""

replace_once(
    "</style>",
    testing_css + "\n</style>"
)


# ==========================================
# 7. ADD TESTING JAVASCRIPT DATA
# ==========================================

testing_js_data = """

const testingEvaluation = [

    {
        metric: "Precision",
        pretrained: 94.15,
        finetuned: 72.21
    },

    {
        metric: "Recall",
        pretrained: 91.11,
        finetuned: 71.61
    },

    {
        metric: "F1-score",
        pretrained: 92.60,
        finetuned: 71.91
    },

    {
        metric: "mAP50",
        pretrained: 97.28,
        finetuned: 79.35
    },

    {
        metric: "mAP50-95",
        pretrained: 91.49,
        finetuned: 56.39
    }

];

"""

replace_once(
    "const tracking = [",
    testing_js_data + "\nconst tracking = ["
)


# ==========================================
# 8. ENABLE TESTING TAB
# ==========================================

replace_once(
    '''    "comparison",
    "findings"''',
    '''    "comparison",
    "testing",
    "findings"'''
)

replace_once(
    '    if (name === "comparison") {',
    '''    if (name === "testing") {

        renderChart(
            "testing-chart",
            testingEvaluation,
            100,
            "%"
        );

        updateTestGraphs();
        updateTestPredictions();

    }

    if (name === "comparison") {'''
)


# ==========================================
# 9. TEST GRAPH GALLERY JAVASCRIPT
# ==========================================

testing_js = """

/* ==============================
   TEST EVALUATION VISUALIZATIONS
============================== */

const TEST_ASSETS = "/static/assets/testing";

const graphDescriptions = {

    "confusion_matrix.png":
        "Shows matched person detections, missed annotations and background false positives at the evaluation operating point.",

    "confusion_matrix_normalized.png":
        "Normalized confusion matrix showing relative detection and background error proportions.",

    "BoxPR_curve.png":
        "Precision-recall relationship across confidence thresholds. Average precision is derived from this relationship.",

    "BoxF1_curve.png":
        "F1-score across confidence thresholds, showing the balance between precision and recall.",

    "BoxP_curve.png":
        "Precision measured across different confidence thresholds.",

    "BoxR_curve.png":
        "Recall measured across different confidence thresholds."

};


function updateTestGraphs() {

    const filename = $("test-graph-select").value;

    $("pretrained-test-graph").src =
        `${TEST_ASSETS}/pretrained/${filename}`;

    $("finetuned-test-graph").src =
        `${TEST_ASSETS}/fine-tuned/${filename}`;

    $("test-graph-description").textContent =
        graphDescriptions[filename] || "";

}


function updateTestPredictions() {

    const batch = $("test-batch-select").value;

    $("test-ground-truth").src =
        `${TEST_ASSETS}/pretrained/val_batch${batch}_labels.jpg`;

    $("pretrained-test-predictions").src =
        `${TEST_ASSETS}/pretrained/val_batch${batch}_pred.jpg`;

    $("finetuned-test-predictions").src =
        `${TEST_ASSETS}/fine-tuned/val_batch${batch}_pred.jpg`;

}


$("test-graph-select").addEventListener(
    "change",
    updateTestGraphs
);


$("test-batch-select").addEventListener(
    "change",
    updateTestPredictions
);


function enlargeTestImage(image) {

    if (!image.complete || !image.naturalWidth) {
        return;
    }

    $("graph-dialog-title").textContent =
        image.alt;

    $("large-graph").src = image.src;

    $("large-graph").alt = image.alt;

    $("graph-dialog").showModal();

}


for (const image of
    document.querySelectorAll(".zoomable")) {

    image.addEventListener("click", () => {

        enlargeTestImage(image);

    });

    image.addEventListener("keydown", event => {

        if (
            event.key === "Enter" ||
            event.key === " "
        ) {

            event.preventDefault();

            enlargeTestImage(image);

        }

    });

    image.addEventListener("error", () => {

        image.alt =
            "Graph unavailable. Check frontend/assets/testing.";

    });

}

"""

replace_once(
    "/* INITIALIZE PAGE */",
    testing_js + "\n/* INITIALIZE PAGE */"
)

# Restore the correct title when viewing training graphs.

replace_once(
    '$("large-graph").src = graph.src;',
    '''$("graph-dialog-title").textContent =
        "YOLO26n Training Results";

    $("large-graph").alt =
        "Enlarged training and validation curves";

    $("large-graph").src = graph.src;'''
)


# ==========================================
# 10. UPDATE RESEARCH FINDINGS
# ==========================================

replace_once(
    """Fine-tuning slightly improved precision,
                    but recall and mean average precision
                    decreased compared with the original
                    pretrained model.""",
    """Fine-tuning slightly improved validation
                    precision, but reduced validation recall
                    and mean average precision. On the
                    held-out test dataset, the pretrained
                    model outperformed the fine-tuned model
                    across all five measured metrics."""
)

replace_once(
    """the validation labels may retain biases
                    towards the pretrained model.""",
    """the validation and test labels may retain
                    biases towards the pretrained model."""
)

replace_once(
    """Based on the current validation metrics
                and practical development-video comparisons,""",
    """Based on the validation metrics, held-out
                test results and practical development-video
                comparisons,"""
)

replace_once(
    """Evaluate future models using unseen,
                    independently annotated footage and
                    verified directional crossing events.""",
    """Extend the held-out evaluation using fully
                    independently annotated footage and
                    verified directional crossing events."""
)

replace_once(
    """This decision is based on observed experimental
                results. Independent final system testing is
                required to establish counting accuracy.""",
    """Held-out testing produced an mAP50 of 97.28%
                for the pretrained model and 79.35%
                for the fine-tuned model. These results
                support the existing model selection.
                Separate system-level evaluation remains
                necessary to establish counting accuracy."""
)


# ==========================================
# 11. CLARIFY VALIDATION COMPARISON
# ==========================================

replace_once(
    "<h2>Detection performance</h2>",
    "<h2>Validation detection performance</h2>"
)

replace_once(
    "<h2>Detailed evaluation results</h2>",
    "<h2>Detailed validation results</h2>"
)


# ==========================================
# 12. BACKUP AND SAVE UPDATED HTML
# ==========================================

if not BACKUP_PATH.exists():

    BACKUP_PATH.write_text(
        HTML_PATH.read_text(encoding="utf-8"),
        encoding="utf-8"
    )

HTML_PATH.write_text(
    html,
    encoding="utf-8"
)

print("\n" + "=" * 55)
print("VISIONTRACK MODEL LAB UPDATED SUCCESSFULLY")
print("=" * 55)

print("Total dataset images: 506")
print("Total person annotations: 3281")
print("Independent Testing tab: Added")
print("Test performance charts: Added")
print("Confusion matrix gallery: Added")
print("Prediction comparison: Added")
print("Existing training results: Preserved")
print("Existing validation results: Preserved")
print("Research findings: Updated")

print(f"\nUpdated file: {HTML_PATH}")
print(f"Original backup: {BACKUP_PATH}")

print("=" * 55)

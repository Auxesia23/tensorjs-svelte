<script lang="ts">
    import * as mobilenet from "@tensorflow-models/mobilenet";
    import * as tf from "@tensorflow/tfjs-core";
    import "@tensorflow/tfjs-backend-webgl";

    interface Prediction {
        className: string;
        probability: number;
    }

    let model: mobilenet.MobileNet;
    let predictionsResult: Prediction[] = $state([]);
    let imageUrl: string | null = $state(null);
    let predictionsLoading: boolean = $state(false);

    const loadModel = async () => {
        await tf.setBackend("webgl");
        await tf.ready();

        const version = 2;
        const alpha = 0.5;
        model = await mobilenet.load({ version, alpha });
        console.log("Model loaded successfully");
        return model;
    };

    const preprocessImage = (imageElement: HTMLImageElement) => {
        const imageTensor = tf.browser.fromPixels(imageElement);
        const resizedImageTensor = tf.image.resizeBilinear(
            imageTensor,
            [224, 224],
        );
        return resizedImageTensor;
    };

    const classifyImage = async (
        model: mobilenet.MobileNet,
        preprocessedImage: tf.Tensor3D,
    ) => {
        const predictions = await model.classify(preprocessedImage);
        return predictions;
    };

    const predictionImage = async () => {
        predictionsLoading = true;
        const imgDisplay = document.getElementById(
            "preview",
        ) as HTMLImageElement;
        const model = await loadModel();
        const preprocessedImage = preprocessImage(imgDisplay);
        predictionsResult = await classifyImage(model, preprocessedImage);
        console.log(predictionsResult);
        predictionsLoading = false;
    };

    const handleFileChange = async (e: Event) => {
        const target = e.target as HTMLInputElement;
        const file = target.files?.[0];
        if (file) {
            imageUrl = URL.createObjectURL(file);
            predictionsResult = [];
        }
    };
</script>

<div class="min-h-screen bg-base-200 flex flex-col items-center p-6 gap-6">
    <!-- Upload -->
    <div class="card w-full max-w-md bg-base-100 shadow-xl">
        <div class="card-body items-center text-center">
            <h2 class="card-title">Image Classification</h2>
            <input
                type="file"
                accept="image/*"
                class="file-input file-input-bordered w-full"
                onchange={handleFileChange}
            />

            {#if imageUrl}
                <img
                    id="preview"
                    src={imageUrl}
                    alt="Uploaded"
                    class="rounded-xl mt-4 max-h-64 object-contain"
                />
                <button disabled={predictionsLoading} class="btn btn-primary mt-4" onclick={predictionImage}>
                    Predict
                </button>
            {/if}
        </div>
    </div>
    
    {#if predictionsLoading}
        <span class="loading loading-bars loading-xl"></span>
    {:else}
        <!-- Predictions -->
        {#if predictionsResult.length > 0}
            <div class="card w-full max-w-md bg-base-100 shadow-xl">
                <div class="card-body">
                    <h3 class="font-bold text-lg">Predictions</h3>
                    <div class="overflow-x-auto">
                        <table class="table">
                            <thead>
                                <tr>
                                    <th>Class</th>
                                    <th>Probability</th>
                                </tr>
                            </thead>
                            <tbody>
                                {#each predictionsResult as pred}
                                    <tr>
                                        <td>{pred.className}</td>
                                        <td
                                            >{(pred.probability * 100).toFixed(
                                                2,
                                            )}%</td
                                        >
                                    </tr>
                                {/each}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        {/if}
    {/if}
</div>

<script lang="ts">
	// Svelte 5 Runes for tracking reactive state
	let fileInput: HTMLInputElement | null = $state(null);
	let uploadStatus = $state('');
	let isUploading = $state(false);

	async function handleUpload(event: Event) {
		event.preventDefault();

		if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
			uploadStatus = 'Please select a file first.';
			return;
		}

		const file = fileInput.files[0];
		const formData = new FormData();
		formData.append('file', file);

		isUploading = true;
		uploadStatus = 'Uploading...';

		try {
			// Sends the request to Axum through the Vite development proxy
			const response = await fetch('/api/receipt', {
				method: 'POST',
				body: formData
			});

			if (response.ok) {
				const message = await response.text();
				uploadStatus = `Success: ${message}`;
			} else {
				const errorText = await response.text();
				uploadStatus = `Upload failed: ${errorText}`;
			}
		} catch (err) {
			uploadStatus = 'Error connecting to the backend server.';
		} finally {
			isUploading = false;
		}
	}
</script>

<main style="max-width: 500px; margin: 2rem auto; font-family: sans-serif;">
	<h1>File Upload</h1>

	<form onsubmit={handleUpload} style="display: flex; flex-direction: column; gap: 1rem;">
		<label for="file-select">Choose a file to send to Axum:</label>
		<input
			id="file-select"
			type="file"
			bind:this={fileInput}
			disabled={isUploading}
		/>

		<button type="submit" disabled={isUploading} style="padding: 0.5rem; cursor: pointer;">
			{isUploading ? 'Processing...' : 'Upload File'}
		</button>
	</form>

	{#if uploadStatus}
		<p style="margin-top: 1rem; padding: 0.5rem; background: #f0f0f0; border-radius: 4px;">
			<strong>Status:</strong> {uploadStatus}
		</p>
	{/if}
</main>
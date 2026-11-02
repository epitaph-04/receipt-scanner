<script lang="ts">
	import ReceiptDetails from '#lib/components/ReceiptDetails.svelte';

	// Svelte 5 Runes for tracking reactive state
	let fileInput: HTMLInputElement | null = $state(null);
	let selectedFile = $state<File | null>(null);
	let previewSrc = $state<string | null>(null);
	let statusMessage = $state('');
	let statusKind = $state<'success' | 'error'>('success');
	let isUploading = $state(false);

	// Reserved slot for scan results — the reconstructed receipt text.
	let receiptText = $state<string | null>(null);

	interface ReceiptItem {
		name: string;
		qty: number;
		price: number;
	}
	interface ReceiptFields {
		merchant: string | null;
		address: string | null;
		date: string | null;
		currency: string | null;
		total: number | null;
		tax: number | null;
		paymentMethod: string | null;
		items: ReceiptItem[];
	}
	let receiptFields = $state<ReceiptFields | null>(null);

	function selectFile(file: File) {
		if (!file.type.startsWith('image/')) {
			statusKind = 'error';
			statusMessage = 'Only image files (PNG, JPG, WEBP) are supported.';
			return;
		}
		if (previewSrc) URL.revokeObjectURL(previewSrc);
		selectedFile = file;
		previewSrc = URL.createObjectURL(file);
		if (statusKind !== 'error') statusMessage = '';
	}

	function handleFileSelected(event: Event) {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];
		if (file) selectFile(file);
	}

	async function handleUpload(event: SubmitEvent) {
		event.preventDefault();

		if (!selectedFile) {
			statusKind = 'error';
			statusMessage = 'Please select a receipt image first.';
			return;
		}

		const formData = new FormData();
		formData.append('file', selectedFile);

		isUploading = true;
		statusMessage = '';

		try {
			// Sends the request to Axum through the Vite development proxy
			const response = await fetch('/api/receipt', {
				method: 'POST',
				body: formData
			});

			if (response.ok) {
				// Backend returns { text: string, fields: object | null }.
				const body = await response.json();
				receiptText = body.text ?? null;
				receiptFields = body.fields ?? null;
				statusKind = 'success';
				statusMessage = 'Receipt scanned — see details below.';
			} else {
				statusKind = 'error';
				statusMessage = (await response.text()) || `Upload failed (${response.status}).`;
			}
		} catch {
			statusKind = 'error';
			statusMessage = 'Could not reach the backend server. Is it running?';
		} finally {
			isUploading = false;
		}
	}
</script>

<main class="min-h-screen bg-gradient-to-b from-slate-50 via-white to-slate-100">
	<div class="mx-auto flex w-full max-w-3xl flex-col gap-8 px-4 py-12">
		<!-- Page header -->
		<header class="text-center">
			<span
				class="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-600 shadow-sm"
			>
				✨ Powered by AI extraction
			</span>
			<h1 class="mt-4 text-3xl font-bold tracking-tight text-slate-900">Receipt Scanner</h1>
			<p class="mx-auto mt-2 max-w-md text-sm text-slate-600">
				Scan a receipt image and get the merchant, date, and every line item extracted
				automatically.
			</p>
		</header>

		<!-- Upload card -->
		<form
			class="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
			aria-label="Upload a receipt"
			onsubmit={handleUpload}
		>
			<h2 class="text-sm font-semibold text-slate-900">Scan a receipt</h2>

			<input
				bind:this={fileInput}
				onchange={handleFileSelected}
				type="file"
				accept="image/*"
				disabled={isUploading}
				class="sr-only"
				id="file-select"
			/>

			<!-- Drop zone / picker -->
			<button
				type="button"
				onclick={() => fileInput?.click()}
				ondragover={(e) => e.preventDefault()}
				ondrop={(e) => {
					e.preventDefault();
					const file = e.dataTransfer?.files[0];
					if (file) selectFile(file);
				}}
				disabled={isUploading}
				class="mt-4 flex w-full flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/50 px-6 py-8 transition
					hover:border-slate-400 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-500
					disabled:cursor-not-allowed disabled:opacity-60"
			>
				{#if selectedFile && previewSrc}
					<img
						src={previewSrc}
						alt="Preview of {selectedFile.name}"
						class="h-32 rounded-lg object-contain shadow"
					/>
					<p class="text-sm font-medium text-slate-700">{selectedFile.name}</p>
					<p class="text-xs text-slate-400">
						{(selectedFile.size / 1024).toFixed(0)} KB · click to change
					</p>
				{:else}
					<div
						class="flex size-12 items-center justify-center rounded-full bg-slate-100 text-xl"
						aria-hidden="true"
					>
						📷
					</div>
					<p class="text-sm font-medium text-slate-700">
						Drop a receipt image here, or click to browse
					</p>
					<p class="text-xs text-slate-400">PNG or JPG, up to 250 MB</p>
				{/if}
			</button>

			<!-- Primary action -->
			<button
				type="submit"
				disabled={isUploading || !selectedFile}
				class="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 py-3 text-sm font-semibold text-white shadow-sm transition
					hover:bg-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-600
					disabled:cursor-not-allowed disabled:bg-slate-300"
			>
				{#if isUploading}
					<svg class="size-4 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
						<circle
							class="opacity-25"
							cx="12"
							cy="12"
							r="10"
							stroke="currentColor"
							stroke-width="4"
						/>
						<path
							class="opacity-75"
							fill="currentColor"
							d="M4 12a8 8 0 0 1 8-8v4a4 4 0 0 0-4 4H4z"
						/>
					</svg>
					Scanning your receipt…
				{:else}
					🔍 Scan Receipt
				{/if}
			</button>

			<!-- Status banners -->
			{#if statusMessage}
				<div
					class={`mt-4 flex items-start gap-2 rounded-xl border px-4 py-3 text-sm ${
						statusKind === 'success'
							? 'border-green-200 bg-green-50 text-green-800'
							: 'border-red-200 bg-red-50 text-red-800'
					}`}
					role="status"
					aria-live="polite"
				>
					<span aria-hidden="true">{statusKind === 'success' ? '✅' : '⚠️'}</span>
					<p class="min-w-0 break-words">{statusMessage}</p>
				</div>
			{/if}
		</form>

		<ReceiptDetails text={receiptText} fields={receiptFields} loading={isUploading} />
	</div>
</main>

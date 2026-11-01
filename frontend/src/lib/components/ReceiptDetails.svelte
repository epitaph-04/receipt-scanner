<script lang="ts">
	let {
		text = null,
		loading = false
	}: { text?: string | null; loading?: boolean } = $props();
</script>

<section
	class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm"
	aria-label="Receipt details"
>
	<header class="flex items-center gap-3 border-b border-slate-100 bg-slate-50/80 px-6 py-4">
		<div
			class="flex size-8 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-sm text-white"
			aria-hidden="true"
		>
			🧾
		</div>
		<div>
			<h2 class="text-sm font-semibold text-slate-900">Receipt details</h2>
			<p class="text-xs text-slate-500">Extracted from your scan</p>
		</div>
	</header>

	<div class="px-6 py-6">
		<!-- Loading: skeleton placeholders -->
		{#if loading}
			<div class="animate-pulse" role="status" aria-live="polite">
				<div class="space-y-3">
					<div class="h-4 w-40 rounded bg-slate-200"></div>
					<div class="h-4 w-56 rounded bg-slate-100"></div>
					<div class="h-4 w-52 rounded bg-slate-100"></div>
					<div class="h-4 w-44 rounded bg-slate-100"></div>
				</div>
				<span class="sr-only">Analyzing receipt…</span>
			</div>

		<!-- Empty: reserved slot -->
		{:else if !text}
			<div
				class="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 px-6 py-12 text-center"
			>
				<div
					class="flex size-12 items-center justify-center rounded-full bg-slate-100 text-xl"
					aria-hidden="true"
				>
					🔍
				</div>
				<p class="mt-3 text-sm font-medium text-slate-700">No receipt scanned yet</p>
				<p class="mt-1 max-w-xs text-xs text-slate-500">
					Scan a receipt above and the recognized text — with original line breaks and spacing —
					will appear here.
				</p>
			</div>

		<!-- Scanned receipt text -->
		{:else}
			<pre
				class="max-h-96 overflow-auto rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-4 font-mono text-[11px] leading-5 text-slate-800 whitespace-pre-wrap break-words"
			>{text}</pre>
		{/if}
	</div>
</section>

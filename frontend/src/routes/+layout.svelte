<script lang="ts">
	import './layout.css';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();
</script>

<svelte:head>
	<title>Receipt Scanner</title>
	<meta
		name="description"
		content="Scan receipts and extract merchant, date, line items and totals automatically."
	/>
</svelte:head>

{@render children()}

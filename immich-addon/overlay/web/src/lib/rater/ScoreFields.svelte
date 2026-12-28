<script lang="ts">
  import Combobox from '#lib/components/shared-components/Combobox.svelte';
  import type { RaterMetric } from '#lib/rater/api.ts';
  import { MAX_ORDERS, MAX_RANGES, bestFirst, type ScoreOrder, type ScoreRange } from '#lib/rater/search.ts';
  import { AssetOrder } from '@immich/sdk';
  import { Button, IconButton, NumberInput, Text } from '@immich/ui';
  import { mdiClose, mdiPlus, mdiSwapVertical } from '@mdi/js';

  type Props = {
    metrics: RaterMetric[];
    ranges: ScoreRange[];
    orders: ScoreOrder[];
    /** What applies without a score to sort by. */
    defaultOrder?: string;
  };

  let { metrics, ranges, orders, defaultOrder = 'Newest first' }: Props = $props();

  let container = $state<HTMLDivElement>();

  // removing the focused button would send the focus to the page body, which closes the search bar
  const remove = (list: unknown[], index: number) => {
    container?.focus();
    list.splice(index, 1);
  };

  const metricByKey = $derived(new Map(metrics.map((metric) => [metric.key, metric])));
  const metricOptions = $derived(metrics.map(({ key, name }) => ({ id: key, label: name, value: key })));

  const selected = (value: string | undefined) => metricOptions.find((option) => option.value === value);
</script>

<div class="flex flex-col gap-2 outline-none" bind:this={container} tabindex="-1">
  <Text fontWeight="medium">Scores</Text>
  {#each ranges as range, index (range)}
    {const metric = $derived(range.metric === undefined ? undefined : metricByKey.get(range.metric))}
    <div class="rounded-xl bg-light-100 p-3 dark:bg-dark-700" data-testid="rater-range">
      <div class="flex items-center gap-1">
        <div class="min-w-0 flex-1">
          <Combobox
            label="Score to filter by"
            hideLabel
            defaultFirstOption
            options={metricOptions}
            selectedOption={selected(range.metric)}
            placeholder="Choose a score"
            onSelect={(option) => {
              range.metric = option?.value;
              range.gte = range.lte = undefined;
            }}
          />
        </div>
        <IconButton
          size="small"
          shape="round"
          color="secondary"
          variant="ghost"
          icon={mdiClose}
          aria-label="Remove score filter"
          onclick={() => remove(ranges, index)}
        />
      </div>
      {#if metric}
        <div class="mt-2 flex items-center gap-2 text-sm">
          <NumberInput
            size="small"
            step="any"
            placeholder={String(metric.min)}
            aria-label="Lowest {metric.name}"
            bind:value={range.gte}
          />
          <span>to</span>
          <NumberInput
            size="small"
            step="any"
            placeholder={String(metric.max)}
            aria-label="Highest {metric.name}"
            bind:value={range.lte}
          />
        </div>
        {#if metric.description}
          <p class="mt-2 text-xs text-gray-500 dark:text-gray-400">{metric.description}</p>
        {/if}
      {/if}
    </div>
  {/each}
  {#if ranges.length < MAX_RANGES}
    <div>
      <Button size="small" variant="ghost" leadingIcon={mdiPlus} onclick={() => void ranges.push({})}
        >Add score filter</Button
      >
    </div>
  {/if}

  <Text class="mt-2" fontWeight="medium">Sort by</Text>
  {#each orders as order, index (order)}
    <div class="rounded-xl bg-light-100 p-3 dark:bg-dark-700" data-testid="rater-order">
      <div class="flex items-center gap-1">
        <div class="min-w-0 flex-1">
          <Combobox
            label="Score to sort by"
            hideLabel
            defaultFirstOption
            options={metricOptions}
            selectedOption={selected(order.metric)}
            placeholder="Choose a score"
            onSelect={(option) => {
              order.metric = option?.value;
              order.direction = bestFirst(option && metricByKey.get(option.value));
            }}
          />
        </div>
        <IconButton
          size="small"
          shape="round"
          color="secondary"
          variant="ghost"
          icon={mdiClose}
          aria-label="Remove sort level"
          onclick={() => remove(orders, index)}
        />
      </div>
      {#if order.metric}
        <Button
          size="small"
          variant="ghost"
          color="secondary"
          class="mt-1"
          leadingIcon={mdiSwapVertical}
          title="Reverse the order"
          onclick={() => (order.direction = order.direction === AssetOrder.Desc ? AssetOrder.Asc : AssetOrder.Desc)}
          >{order.direction === AssetOrder.Desc ? 'Highest first' : 'Lowest first'}</Button
        >
      {/if}
    </div>
  {:else}
    <Text size="small" color="muted">{defaultOrder}</Text>
  {/each}
  {#if orders.length < MAX_ORDERS}
    <div class="pb-3">
      <Button
        size="small"
        variant="ghost"
        leadingIcon={mdiPlus}
        onclick={() => void orders.push({ direction: AssetOrder.Desc })}
        >{orders.length > 0 ? 'Then sort by' : 'Sort by a score'}</Button
      >
    </div>
  {/if}
</div>

# Immich add-on

Shows takeout-rater's scores inside [Immich](https://immich.app): a **Ratings** page that filters and sorts by
scores together with Immich's own filters (people, places, dates, albums, tags, camera, ...), a **Scores** filter in
Immich's search bar, and a **Scores** list in the info panel of each photo.

The add-on is Immich's official server image plus a few files. Built for **Immich v3.4.2**.

![Ratings page](../docs/pr-screenshots/immich-addon-ratings.png)

In the search bar, scores also work together with a text search. A text search ranks all photos instead of leaving some
out, so sorting it by a score sorts the 500 best matches.

![Scores in the search bar](../docs/pr-screenshots/immich-addon-search.png)

## Install

Back up Immich's database first ([how](https://docs.immich.app/administration/backup-and-restore/)).

1. Build the image. For a Raspberry Pi, build it on a PC (no emulation needed) and copy it over:

   ```sh
   docker buildx build --platform linux/arm64 -t takeout-rater-immich:v3.4.2 --load immich-addon
   docker save takeout-rater-immich:v3.4.2 | ssh user@pi docker load
   ```

   Or run the *Immich add-on* workflow on GitHub with *publish* ticked, which pushes
   `ghcr.io/felixdombek/takeout-rater-immich:v3.4.2` for amd64 and arm64.
2. In Immich's `docker-compose.yml`, use it as the `image` of `immich-server`, and run `docker compose up -d`.
   Nothing else changes, and the machine learning container stays as it is.
3. In Immich, create an API key with the permissions `asset.read` and `asset.update`.
4. In takeout-rater, open **Scoring → Send scores to Immich**, and enter Immich's address and the key.

Send again after scoring more photos; changed scores are updated.

To remove the add-on, put the original `image` line back. Immich ignores the leftover scores;
`DROP SCHEMA takeout_rater CASCADE;` deletes them.

## Updating Immich

The image is tied to one Immich version, so pin that version and update both together:

1. Copy `patches/v3.4.2.patch` to the new version's name and change `IMMICH_VERSION` in `Dockerfile`, `tests/compose.yaml`
   and `.github/workflows/immich-addon.yml`.
2. Build. If a hook no longer applies or a type changed, the build fails and says where.
3. Run the tests below.

Known change in v4: `createZodDto` in `rater.dto.ts` comes from `@immich/nestjs-standard-schema/zod` instead of `nestjs-zod`.

## How it works

| Path | What |
|---|---|
| `overlay/server/src/rater/` | API under `/api/rater`: metrics, score upload, scores of a photo, search for the Ratings page (`search`) and for Immich's search page (`search/metadata`, `search/smart`) |
| `overlay/web/src/` | Ratings page, Scores filter of the search bar, Scores list |
| `patches/<version>.patch` | The lines in Immich's own files that load the above |

- Scores are in their own Postgres schema, `takeout_rater`, created on first use. Immich's migrations and drift check only
  look at `public`, so the unmodified server still starts on the same database. No migration is added to Immich's list,
  because the unmodified server would refuse to start with one it does not know.
- `search/metadata` and `search/smart` take the same terms as Immich's own two searches and go through its search
  service, so permissions and text encoding are Immich's.
- Uploaded scores are matched to the API key owner's photos by SHA-1 of the file. Immich stores a different hash for
  external libraries (of the path), so photos there are not found.
- The database user must be allowed to create a schema. The one in Immich's default setup is.

## Tests

They need an empty Immich, which `compose.yaml` starts and forgets again. Its machine learning server is a small stand-in
(`fake-ml.mjs`):

```sh
docker build -t takeout-rater-immich:v3.4.2 immich-addon
docker compose -f immich-addon/tests/compose.yaml up -d
pytest immich-addon/tests
docker compose -f immich-addon/tests/compose.yaml down
```

## License

The files in `overlay/web` and `patches` contain code from Immich, so this folder is under Immich's license, AGPL-3.0.
